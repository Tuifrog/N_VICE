impl<'a> Lower<'a> {
    fn buffer(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Buffer {
            data,
            addr,
            soffset,
            offset,
            offen,
            idxen,
            format,
            lds,
            tfe,
            ..
        } = &inst.fields
        else {
            unreachable!()
        };
        let name = inst.name();
        if name == "buffer_gl0_inv" || name == "buffer_gl1_inv" {
            // The host has no console buffer cache to invalidate.
            return Ok(());
        }
        if *lds || *tfe {
            return Err("a buffer access to LDS or with tfe");
        }
        if format.is_some() && !(name.starts_with("tbuffer_load_format_") || name.starts_with("tbuffer_store_format_")) {
            return Err(name);
        }
        let site = (b, i);
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let store = name.starts_with("buffer_store_") || name.starts_with("tbuffer_store_");
        // DXIL atomic operations: add, and, or, xor, signed and unsigned
        // min and max, exchange; compare-exchange apart.
        let atomic = match name.strip_prefix("buffer_atomic_") {
            None => None,
            Some("add" | "sub") => Some(0),
            Some("and") => Some(1),
            Some("or") => Some(2),
            Some("xor") => Some(3),
            Some("smin") => Some(4),
            Some("smax") => Some(5),
            Some("umin") => Some(6),
            Some("umax") => Some(7),
            Some("swap") => Some(8),
            Some("cmpswap") => Some(u32::MAX),
            Some("inc" | "dec") => Some(u32::MAX-1),
            Some("csub" | "fmin" | "fmax") => Some(u32::MAX-5),
            Some("fcmpswap") => Some(u32::MAX-2),
            Some(s) if integer_memory_atomic(s).is_some_and(|(_,wide)|wide)=>Some(u32::MAX-3),
            Some(s) if WideFloatAtomic::from_suffix(s).is_some()=>Some(u32::MAX-4),
            Some(_) => return Err(name),
        };
        // Byte and 16-bit accesses: bits, and whether a load sign-extends.
        let narrow = match name {
            "buffer_load_ubyte" | "buffer_store_byte" | "buffer_load_ubyte_d16" | "buffer_load_ubyte_d16_hi" | "buffer_store_byte_d16_hi" => Some((8, false)),
            "buffer_load_sbyte" | "buffer_load_sbyte_d16" | "buffer_load_sbyte_d16_hi" => Some((8, true)),
            "buffer_load_ushort" | "buffer_store_short" | "buffer_load_short_d16" | "buffer_load_short_d16_hi" | "buffer_store_short_d16_hi" => Some((16, false)),
            "buffer_load_sshort" => Some((16, true)),
            _ => None,
        };
        // d16: two 16-bit channels per VGPR, low half first.
        let d16 = name.contains("_format_d16_");
        let plain = name.replace("_format_d16_hi_", "_format_").replace("_format_d16_", "_format_");
        let (typed, count) = match plain
            .strip_prefix("buffer_load_")
            .or(plain.strip_prefix("buffer_store_"))
            .or(plain.strip_prefix("tbuffer_load_"))
            .or(plain.strip_prefix("tbuffer_store_"))
        {
            _ if atomic.is_some() || narrow.is_some() => (false, 1),
            Some("dword") => (false, 1),
            Some("dwordx2") => (false, 2),
            Some("dwordx3") => (false, 3),
            Some("dwordx4") => (false, 4),
            Some("format_x") => (true, 1),
            Some("format_xy") => (true, 2),
            Some("format_xyz") => (true, 3),
            Some("format_xyzw") => (true, 4),
            _ => return Err(name),
        };
        let Operand::Vector { reg: areg, .. } = *addr else {
            return Err("a buffer address");
        };
        let vaddr = |l: &mut Self, k: u8| -> Result<V, Why> {
            let reg=areg.checked_add(k).ok_or("buffer address VGPR overflow")?;
            let v = inst.read(Reg::V(reg)).ok_or("a buffer address")?;
            l.i32_of(v)
        };
        let index = if *idxen { Some(vaddr(self, 0)?) } else { None };
        let mut off = self.s.m.i32(u32::from(*offset));
        let checked_offsets=atomic==Some(u32::MAX-5);
        let mut offset_valid=None;
        let add_offset=|l:&mut Self,old:V,delta:V,valid:&mut Option<V>| {
            let sum=l.s.m.bin(c,Bin::Add,old,delta);
            if checked_offsets {
                let fits=l.s.m.cmp(c,pred::IUGE,sum,old);
                *valid=Some(match *valid {Some(g)=>l.s.m.bin(c,Bin::And,g,fits),None=>fits});
            }
            sum
        };
        if *offen {
            let o = vaddr(self, u8::from(*idxen))?;
            off = add_offset(self,off,o,&mut offset_valid);
        }
        if !matches!(
            soffset,
            Operand::Scalar { code: NULL, .. } | Operand::Const(128)
        ) {
            let so = self.operand(inst, soffset)?;
            off = add_offset(self,off,so,&mut offset_valid);
        }
        let src = self
            .descriptors
            .get(&(site, false))
            .copied()
            .ok_or("an untracked buffer")?;
        let used = self.used_kind(src);
        if implicit_fp32_partial(name) {
            let Source::Built{address,bits,words}=src else{return Err("implicit partial format requires a statically built descriptor");};
            if *offen || *idxen || !matches!(soffset,Operand::Scalar{code:NULL,..}|Operand::Const(128)) || address.offset!=0 || address.dynamic.is_some() || *bits!=0 || !implicit_fp32_descriptor(*words,count,*offset) {
                return Err("implicit partial format requires linear fixed FP32 descriptor");
            }
            if !used.is_some_and(|u|matches!(u.kind,ResourceType::Uav|ResourceType::Srv) && (!store||u.kind==ResourceType::Uav)){return Err("implicit partial format root view kind");}
            let Some(Operand::Vector{reg,..})=*data else{return Err("implicit partial format data");};
            let hi=name.contains("_d16_hi_");let regs=if d16{count.div_ceil(2)}else{count};
            let vals=if store{self.vgprs(inst,data.as_ref().ok_or("implicit partial store source")?,regs as u8)?}else{vec![]};
            if !store && (reg.checked_add(regs as u8-1).is_none() || inst.write(Reg::V(reg)).is_none()){return Err("implicit partial load destination");}
            let old=if !store && hi{Some(self.i32_of(inst.read(Reg::V(reg)).ok_or("implicit high half old destination")?)?)}else{None};
            let mut byte=self.s.m.i32(u32::from(*offset));let c=self.cur;let zero=self.s.m.i32(0);let mut valid=self.s.m.bool(true);
            if let Some(bias)=self.root_bias(address.param){let sum=self.s.m.bin(c,Bin::Add,byte,bias);valid=self.s.m.cmp(c,pred::IUGE,sum,byte);byte=sum;}
            let limit=self.s.m.i32(0x7fff_ffc0);let safe=self.s.m.cmp(c,pred::IULE,byte,limit);valid=self.s.m.bin(c,Bin::And,valid,safe);let three=self.s.m.i32(3);let low=self.s.m.bin(c,Bin::And,byte,three);let aligned=self.s.m.cmp(c,pred::EQ,low,zero);valid=self.s.m.bin(c,Bin::And,valid,aligned);
            if let Some(g)=guard{valid=self.s.m.bin(c,Bin::And,valid,g);}
            let h=self.handle(site,src,false,(if used.is_some_and(|u|u.kind==ResourceType::Uav){0x100b}else{11},0))?;let iu=self.s.m.undef(self.s.t.i32);
            if store {
                let mut args=vec![h,byte,iu];
                for k in 0..count as usize{let mut x=vals[if d16{k/2}else{k}];if d16{if hi||k%2!=0{let shift=self.s.m.i32(16);x=self.s.m.bin(c,Bin::LShr,x,shift);}let mask=self.s.m.i32(0xffff);x=self.s.m.bin(c,Bin::And,x,mask);let f=self.s.op(c,"legacyF16ToF32",Attr::ReadNone,self.s.t.f32,131,&[x]);x=self.as_int(f);}args.push(x);}
                args.resize(7,iu);args.push(self.s.m.i8((1u8<<count)-1));args.push(self.s.m.i32(4));let at=self.begin_guarded(Some(valid));self.s.op(self.cur,"rawBufferStore.i32",Attr::NoUnwind,self.s.t.void,140,&args);self.end_guarded(at,&[]);
            }else{
                let old=old.ok_or("implicit high half load old destination")?;let at=self.begin_guarded(Some(valid));let mask=self.s.m.i8(1);let align=self.s.m.i32(4);let r=self.s.op(self.cur,"rawBufferLoad.f32",Attr::ReadOnly,self.s.t.res_ret,139,&[h,byte,iu,mask,align]);let f=self.s.m.extract(self.cur,r,0);let bits=self.f16_bits(f,false);let zero=self.s.m.i32(0);let bits=self.end_guarded(at,&[(bits,zero)])[0];let c=self.cur;
                let mask=self.s.m.i32(0xffff);let lo=self.s.m.bin(c,Bin::And,old,mask);let sh=self.s.m.i32(16);let hi=self.s.m.bin(c,Bin::Shl,bits,sh);let result=self.s.m.bin(c,Bin::Or,lo,hi);self.write(inst,Reg::V(reg),result,guard);
            }
            return Ok(());
        }
        // Sixteen bits a channel through a view loaded from a fixed place of
        // a table, where every access through that place moves halves: the
        // bits go as they are, as unsigned integers through an unsigned
        // handle, and the host is told the place, where it shows a 16-bit
        // float or signed view as its unsigned twin
        // ([`super::HostShader::half_views`]).
        let half = if typed { self.half_place(src, inst) } else { None };
        let halves = half.is_some();
        let (base, extra) = self.built_offset(src)?;
        if base != 0 {
            let b = self.s.m.i32(base);
            off = add_offset(self,off,b,&mut offset_valid);
        }
        if let Some(x) = extra {
            off = add_offset(self,off,x,&mut offset_valid);
        }
        // A buffer the program picks from the view heap by an index it
        // computes: no used-resource entry gives its stride, the host's
        // table by heap slot does; the access becomes a raw one at the
        // element's byte. (Also tells the host this shader reads such
        // buffers.)
        let mut index = index;
        if let Some(stride) = self.slot_stride(src)?
            && let Some(element) = index
            && !typed
            && used.is_none()
        {
            let at = self.s.m.bin(c, Bin::Mul, element, stride);
            off = self.s.m.bin(c, Bin::Add, at, off);
            index = None;
        }
        // A structured buffer by its used-resource entry's stride: raw
        // bytes too. The host makes its buffer views raw (a raw read
        // through a structured view gives zeros on NVIDIA), and one kind
        // of view can then serve every shader that reads the buffer.
        if let (Some(element), Some(u)) = (index, used)
            && !typed
            && u.kind != ResourceType::Cbv
            && u.stride >= 4
            && u.stride.is_multiple_of(4)
        {
            let k = self.s.m.i32(u.stride);
            let at = self.s.m.bin(c, Bin::Mul, element, k);
            off = self.s.m.bin(c, Bin::Add, at, off);
            index = None;
        }
        if used.is_some_and(|u| u.kind == ResourceType::Cbv) && !typed {
            if store || atomic.is_some() || narrow.is_some() {
                return Err("a non-dword buffer read or a write through a CBV");
            }
            // A constant buffer read per lane (a dynamically indexed array).
            // shortcut: the console's CBV descriptor is taken to have a 16-byte
            // stride, as the vector loads of whole rows suggest.
            let byte = match index {
                Some(i) => {
                    let sixteen = self.s.m.i32(16);
                    let rows = self.s.m.bin(c, Bin::Mul, i, sixteen);
                    self.s.m.bin(c, Bin::Add, rows, off)
                }
                None => off,
            };
            let Some(Operand::Vector { reg, .. }) = *data else {
                return Err("a buffer result");
            };
            // A table's constant view: its bytes where they lie
            // ([`Self::table_constants`]).
            let placed = self.table_constants(src)?;
            if placed.is_some() {
                self.note_constants(src, None);
            }
            let h = match placed {
                Some((h, _)) => h,
                None => self.handle(site, src, false, (13, 0x1_0000))?,
            };
            for k in 0..count {
                let four = self.s.m.i32(4 * k);
                let a = self.s.m.bin(c, Bin::Add, byte, four);
                let x = match placed {
                    Some((_, at)) => self.constants_dword(h, at, a),
                    None => self.cbuffer_dword(h, a),
                };
                self.write(inst, Reg::V(reg + k as u8), x, guard);
            }
            return Ok(());
        }
        let uav = store || atomic.is_some() || used.is_some_and(|u| u.kind == ResourceType::Uav);
        let u = if uav { 0x1000 } else { 0 };
        let iu = self.s.m.undef(self.s.t.i32);
        // A raw buffer (stride 1) by index: the index is the byte.
        if !typed
            && let Some(element) = index
            && used.is_some_and(|u| u.stride == 1)
        {
            off = self.s.m.bin(c, Bin::Add, element, off);
            index = None;
        }
        // Every access through a raw handle (all but typed ones through a
        // format view) reads and writes at its byte plus the bytes the
        // host's raw view begins before the console's view
        // (`shader.rs` `SLOT_SHIFTS`). One kind of view, raw, then serves
        // every access to an untyped buffer. (An access still by index has
        // no stride the code or the host knows, and stops below.)
        let guest_off=off;
        let mut format_shift_valid=None;
        if (!typed || format.is_some())
            && index.is_none()
            && let Some(shift) = self.view_shift(src)?
        {
            if (store && format.is_some()) || atomic.is_some() {let byte=self.s.m.bin(self.cur,Bin::Add,off,shift);format_shift_valid=Some(self.s.m.cmp(self.cur,pred::IUGE,byte,off));off=byte;}else{off = self.shifted(off, shift);}
        }
        if let Some((bits, signed)) = narrow {
            // Below a dword: raw buffers are read and written in dwords on
            // 4 bytes, so the dword that holds the value is read and
            // shifted, or changed with a masked compare-exchange touching
            // only the value's own bits (other lanes may write the rest of
            // the dword at the same time). A 16-bit value at a dword's
            // last byte continues in the next dword.
            let byte = match index {
                None => off,
                Some(_) => return Err("a byte or 16-bit buffer access by index"),
            };
            let h = self.handle(site, src, false, (11 | u, 0))?;
            let k3 = self.s.m.i32(3);
            let within = self.s.m.bin(c, Bin::And, byte, k3);
            let aligned = self.s.m.bin(c, Bin::Sub, byte, within);
            let shift = self.s.m.bin(c, Bin::Shl, within, k3);
            let four = self.s.m.i32(4);
            let next = self.s.m.bin(c, Bin::Add, aligned, four);
            let ones = self.s.m.i32(if bits == 8 { 0xff } else { 0xffff });
            let zero = self.s.m.i32(0);
            let k8 = self.s.m.i32(8);
            let straddles = self.s.m.cmp(c, pred::EQ, within, k3);
            if !store {
                let mask = self.s.m.i8(1);
                let align = self.s.m.i32(4);
                let dword = |l: &mut Self, at: V| {
                    let c=l.cur;
                    let r = l.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        l.s.t.res_ret,
                        139,
                        &[h, at, iu, mask, align],
                    );
                    let f = l.s.m.extract(c, r, 0);
                    l.as_int(f)
                };
                let low = dword(self, aligned);
                let mut x = self.s.m.bin(c, Bin::LShr, low, shift);
                if bits == 16 {
                    let at=self.begin_guarded(Some(straddles));
                    let high = dword(self, next);
                    let high = self.s.m.bin(self.cur, Bin::Shl, high, k8);
                    let high = self.end_guarded(at,&[(high,zero)])[0];
                    x = self.s.m.bin(self.cur, Bin::Or, x, high);
                }
                let c=self.cur;
                x = self.s.m.bin(c, Bin::And, x, ones);
                if signed {
                    let up = self.s.m.i32(32 - bits);
                    x = self.s.m.bin(c, Bin::Shl, x, up);
                    x = self.s.m.bin(c, Bin::AShr, x, up);
                }
                let Some(Operand::Vector { reg, .. }) = *data else {
                    return Err("a buffer result");
                };
                if name.contains("_d16") {
                    let old=self.i32_of(inst.read(Reg::V(reg)).ok_or("buffer d16 old destination")?)?;
                    let half=self.s.m.i32(0xffff);
                    x=self.s.m.bin(c,Bin::And,x,half);
                    let keep=if name.ends_with("_hi") {
                        let k=self.s.m.i32(16);
                        x=self.s.m.bin(c,Bin::Shl,x,k);
                        half
                    } else { self.s.m.i32(0xffff0000) };
                    let old=self.s.m.bin(c,Bin::And,old,keep);
                    x=self.s.m.bin(c,Bin::Or,old,x);
                }
                self.write(inst, Reg::V(reg), x, guard);
                return Ok(());
            }
            let d = data.as_ref().ok_or("buffer store data")?;
            let mut v = self.vgprs(inst, d, 1)?[0];
            if name.ends_with("_d16_hi") {
                let k=self.s.m.i32(16);
                v=self.s.m.bin(c,Bin::LShr,v,k);
            }
            let v = self.s.m.bin(c, Bin::And, v, ones);
            let all = self.s.m.i32(u32::MAX);
            let clear = self.s.m.bin(c, Bin::Shl, ones, shift);
            let keep = self.s.m.bin(c, Bin::Xor, clear, all);
            let set = self.s.m.bin(c, Bin::Shl, v, shift);
            let keep_next = self.s.m.i32(0xffff_ff00);
            let set_next = self.s.m.bin(c, Bin::LShr, v, k8);
            let at = self.begin_guarded(guard);
            self.raw_masked_store(h,aligned,keep,set);
            if bits == 16 {
                let second = self.begin_guarded(Some(straddles));
                self.raw_masked_store(h,next,keep_next,set_next);
                self.end_guarded(second, &[]);
            }
            self.end_guarded(at, &[]);
            return Ok(());
        }
        if let Some(op) = atomic {
            let d = data.as_ref().ok_or("buffer atomic data")?;
            if op==u32::MAX-5 {
                // Raw tracked UAV only. Do not infer typed/structured
                // addressing or the floating denormal mode from the name.
                if *idxen || index.is_some() || !matches!(src,Source::Loaded{..}) || !used.is_some_and(|u|u.kind==ResourceType::Uav && u.stride==1) {
                    return Err("buffer csub/fp32 minmax needs raw heap UAV");
                }
                let returns=matches!(inst.fields,Fields::Buffer{cache,..} if cache.glc);
                if name=="buffer_atomic_csub" && !returns {return Err("buffer csub requires GLC");}
                if name!="buffer_atomic_csub" && self.float_mode.field(4,2)!=Some(3) {return Err("buffer FP32 minmax requires preserved denormals");}
                let data=self.vgprs(inst,d,1)?[0];
                let Operand::Vector{reg,..}=*d else{return Err("buffer atomic source");};
                if returns && inst.write(Reg::V(reg)).is_none(){return Err("buffer atomic SSA destination");}
                let h=self.handle(site,src,false,(0x100b,0))?;
                let active=self.atomic_address_guard(guest_off,false,guard);
                let active=match format_shift_valid {Some(g)=>self.s.m.bin(self.cur,Bin::And,active,g),None=>active};
                let active=match offset_valid {Some(g)=>self.s.m.bin(self.cur,Bin::And,active,g),None=>active};
                let at=self.begin_guarded(Some(active));
                let old=if name=="buffer_atomic_csub" {self.raw_atomic_counter(h,off,data,MemoryCounter::Csub)} else {self.raw_atomic_minmax32(h,off,data,name=="buffer_atomic_fmax")};
                let zero=self.s.m.i32(0);let old=self.end_guarded(at,&[(old,zero)])[0];
                if returns {self.write(inst,Reg::V(reg),old,guard);}
                return Ok(());
            }
            if op==u32::MAX-4 {
                if index.is_some() || !matches!(src,Source::Loaded{..}) || !used.is_some_and(|u|u.kind==ResourceType::Uav && u.stride==1){return Err("wide FP buffer atomic needs raw heap UAV");}
                let kind=WideFloatAtomic::from_suffix(name.strip_prefix("buffer_atomic_").ok_or(name)?).ok_or(name)?;
                let compare=matches!(kind,WideFloatAtomic::Compare);let flush=self.wide_float_atomic_mode(kind)?;
                let vals=self.vgprs(inst,d,if compare{4}else{2})?;
                let Operand::Vector{reg,..}=*d else{return Err("wide FP buffer data");};let high=reg.checked_add(1).ok_or("wide FP buffer overflow")?;
                let returns=matches!(inst.fields,Fields::Buffer{cache,..} if cache.glc);
                if returns && (inst.write(Reg::V(reg)).is_none()||inst.write(Reg::V(high)).is_none()){return Err("wide FP buffer SSA destination");}
                let (value,cmp)=self.integer_atomic_words(&vals,true,compare);
                let h=self.handle(site,src,false,(0x100b,0))?;let active=self.atomic_address_guard(guest_off,true,guard);
                let active=match format_shift_valid {Some(g)=>self.s.m.bin(self.cur,Bin::And,active,g),None=>active};let at=self.begin_guarded(Some(active));
                let old=self.raw_atomic_float64(h,off,value,cmp,kind,flush);let ty=self.s.m.int(64);let zero=self.s.m.int_const(ty,0);let old=self.end_guarded(at,&[(old,zero)])[0];
                if returns {let (lo,hi)=self.split64(old);self.write(inst,Reg::V(reg),lo,guard);self.write(inst,Reg::V(high),hi,guard);}return Ok(());
            }
            if op==u32::MAX-3 {
                if index.is_some() || !matches!(src,Source::Loaded{..}) || !used.is_some_and(|u|u.kind==ResourceType::Uav && u.stride==1) {return Err("wide buffer atomic needs a raw heap UAV");}
                let (kind,wide)=integer_memory_atomic(name.strip_prefix("buffer_atomic_").ok_or(name)?).ok_or(name)?;
                let compare=matches!(kind,IntegerMemoryAtomic::Compare);
                let vals=self.vgprs(inst,d,if compare{4}else{2})?;
                let Operand::Vector{reg,..}=*d else{return Err("wide buffer atomic data");};
                let returns=matches!(inst.fields,Fields::Buffer{cache,..} if cache.glc);
                let high=reg.checked_add(1).ok_or("wide buffer atomic register overflow")?;
                if returns && (inst.write(Reg::V(reg)).is_none() || inst.write(Reg::V(high)).is_none()){return Err("wide buffer atomic SSA destination");}
                let (value,cmp)=self.integer_atomic_words(&vals,wide,compare);
                let h=self.handle(site,src,false,(0x100b,0))?;
                let aligned=self.atomic_address_guard(guest_off,true,guard);
                let aligned=match format_shift_valid {Some(g)=>self.s.m.bin(self.cur,Bin::And,aligned,g),None=>aligned};
                let at=self.begin_guarded(Some(aligned));
                let old=self.raw_integer_atomic(h,off,kind,wide,value,cmp);
                let ty=self.s.m.int(64);let zero=self.s.m.int_const(ty,0);
                let old=self.end_guarded(at,&[(old,zero)])[0];
                if returns {let (lo,hi)=self.split64(old);self.write(inst,Reg::V(reg),lo,guard);self.write(inst,Reg::V(high),hi,guard);}
                return Ok(());
            }

            let vals = self.vgprs(inst, d, if op==u32::MAX || op==u32::MAX-2 { 2 } else { 1 })?;
            let flush=if op==u32::MAX-2 {Some(self.atomic_compare_flush()?)}else{None};
            let (h, coords) = match index {
                Some(_) => return Err("a structured buffer of unknown stride"),
                None => (self.handle(site, src, false, (11 | u, 0))?, [off, iu, iu]),
            };
            let Operand::Vector { reg, .. } = *d else {
                return Err("buffer atomic data");
            };
            let returns = matches!(inst.fields, Fields::Buffer { cache, .. } if cache.glc);
            let old = match inst.read(Reg::V(reg)) {
                Some(v) if returns => self.i32_of(v)?,
                _ => self.s.m.i32(0),
            };
            let active=match (guard,format_shift_valid) { (Some(a),Some(b))=>Some(self.s.m.bin(self.cur,Bin::And,a,b)), (a,b)=>a.or(b) };
            let at = self.begin_guarded(active);
            let i32t = self.s.t.i32;
            let r = if op == u32::MAX-1 {
                let counter=MemoryCounter::from_suffix(name.strip_prefix("buffer_atomic_").ok_or(name)?).ok_or(name)?;
                self.raw_atomic_counter(h,off,vals[0],counter)
            } else if op==u32::MAX-2 {
                self.raw_atomic_float_compare(h,off,vals[1],vals[0],flush.expect("float mode"))
            } else if op == u32::MAX {
                // cmpswap: data is (new, compare).
                let mut args = vec![h];
                args.extend(coords);
                args.extend([vals[1], vals[0]]);
                self.s.op(
                    self.cur,
                    "atomicCompareExchange.i32",
                    Attr::NoUnwind,
                    i32t,
                    79,
                    &args,
                )
            } else {
                let mut args = vec![h, self.s.m.i32(op)];
                args.extend(coords);
                let mut value=vals[0];
                if name=="buffer_atomic_sub" {
                    let zero=self.s.m.i32(0);
                    value=self.s.m.bin(self.cur,Bin::Sub,zero,value);
                }
                args.push(value);
                self.s
                    .op(self.cur, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &args)
            };
            let r = self.end_guarded(at, &[(r, old)])[0];
            if returns {
                self.write(inst, Reg::V(reg), r, None);
            }
            return Ok(());
        }
        if store && format.is_some() {
            if *offen || !matches!(soffset,Operand::Scalar{code:NULL,..}|Operand::Const(128)) || base!=0 || extra.is_some(){return Err("MTBUF store needs fixed offset");}
            // Explicit-format stores can use raw dwords when all channels
            // are IEEE32 and the descriptor is a tracked raw heap UAV.
            let (bits,numeric)=buffer_format(format.unwrap()).ok_or("MTBUF store format")?;
            if !matches!(numeric,Numeric::Float) || bits.len()!=count as usize || bits.iter().any(|&w|w!=32) || index.is_some() || !matches!(src,Source::Loaded{..}) || !used.is_some_and(|u|u.kind==ResourceType::Uav && u.stride==1) {return Err("MTBUF store needs matching FP32 raw UAV format");}
            let vals=self.vgprs(inst,data.as_ref().ok_or("MTBUF store source")?,if d16{count.div_ceil(2) as u8}else{count as u8})?;
            let mut words=Vec::new();
            for k in 0..count as usize {
                let mut x=vals[if d16{k/2}else{k}];
                if d16 {if k%2!=0 {let sh=self.s.m.i32(16);x=self.s.m.bin(self.cur,Bin::LShr,x,sh);}let mask=self.s.m.i32(0xffff);x=self.s.m.bin(self.cur,Bin::And,x,mask);let f=self.s.op(self.cur,"legacyF16ToF32",Attr::ReadNone,self.s.t.f32,131,&[x]);x=self.as_int(f);}
                words.push(x);
            }
            let h=self.handle(site,src,false,(0x100b,0))?;let mut valid=self.raw_range_valid(h,off,4*count,4);
            if let Some(g)=format_shift_valid {valid=self.s.m.bin(self.cur,Bin::And,valid,g);}
            let valid=match guard{Some(g)=>self.s.m.bin(self.cur,Bin::And,valid,g),None=>valid};
            let mut args=vec![h,off,iu];args.extend(words);args.resize(7,iu);args.push(self.s.m.i8((1u8<<count)-1));args.push(self.s.m.i32(4));
            let at=self.begin_guarded(Some(valid));self.s.op(self.cur,"rawBufferStore.i32",Attr::NoUnwind,self.s.t.void,140,&args);self.end_guarded(at,&[]);return Ok(());
        }
        if store {
            let regs = if d16 { count.div_ceil(2) } else { count };
            let mut vals =
                self.vgprs(inst, data.as_ref().ok_or("buffer store data")?, regs as u8)?;
            if d16 {
                // Moving halves (`halves`), each 16 bits as they are.
                // Otherwise:
                // shortcut: d16 data is taken as f16 (integer formats would
                // keep 16 bits), widened for the 32-bit float store.
                let mut wide = Vec::new();
                for k in 0..count {
                    let mut x = vals[(k / 2) as usize];
                    if k % 2 == 1 {
                        let k16 = self.s.m.i32(16);
                        x = self.s.m.bin(c, Bin::LShr, x, k16);
                    }
                    if halves {
                        let low = self.s.m.i32(0xffff);
                        wide.push(self.s.m.bin(c, Bin::And, x, low));
                        continue;
                    }
                    let f32t = self.s.t.f32;
                    let f = self
                        .s
                        .op(c, "legacyF16ToF32", Attr::ReadNone, f32t, 131, &[x]);
                    wide.push(self.as_int(f));
                }
                vals = wide;
            }
            let mut args = Vec::new();
            let (op, name) = if typed {
                // shortcut: typed stores are taken to write all four channels
                // of a float format.
                if count != 4 || *offen || *offset != 0 {
                    return Err("a typed buffer store of some channels or at an offset");
                }
                if let Some(place) = half {
                    // Four unsigned integers.
                    self.half_views.insert(place);
                    self.half_accesses += 1;
                    args.push(self.handle(site, src, false, (10 | u, 0x405))?);
                    args.extend([index.unwrap_or(self.s.m.i32(0)), iu]);
                    args.extend(vals);
                    (69, "bufferStore.i32")
                } else {
                    args.push(self.handle(site, src, false, (10 | u, 0x409))?);
                    args.extend([index.unwrap_or(self.s.m.i32(0)), iu]);
                    for x in vals {
                        args.push(self.as_float(x));
                    }
                    (69, "bufferStore.f32")
                }
            } else {
                match index {
                    Some(_) => return Err("a structured buffer of unknown stride"),
                    None => {
                        args.push(self.handle(site, src, false, (11 | u, 0))?);
                        args.extend([off, iu]);
                    }
                }
                args.extend(&vals);
                args.resize(3 + 4, iu);
                (140, "rawBufferStore.i32")
            };
            args.push(self.s.m.i8(if typed { 0xF } else { (1u8 << count) - 1 }));
            if !typed {
                args.push(self.s.m.i32(4));
            }
            let at = self.begin_guarded(guard);
            let void = self.s.t.void;
            self.s.op(self.cur, name, Attr::NoUnwind, void, op, &args);
            self.end_guarded(at, &[]);
            return Ok(());
        }
        if let Some(f) = *format {
            if index.is_some() {
                return Err("a typed-format load by index");
            }
            let h = self.handle(site, src, false, (11 | u, 0))?;
            let Some(Operand::Vector { reg, .. }) = *data else {
                return Err("a buffer result");
            };
            let regs=if d16{count.div_ceil(2)}else{count};
            if reg.checked_add(regs as u8-1).is_none() || (0..regs as u8).any(|k|inst.write(Reg::V(reg+k)).is_none()){return Err("MTBUF load destination");}
            if d16 && !buffer_format(f).is_some_and(|(bits,numeric)|matches!(numeric,Numeric::Float) && bits.iter().all(|&w|w==32)){return Err("MTBUF D16 non-float conversion");}
            let words=self.format_load(h,off,f,count)?;
            if d16 {
                for (k,pair) in words.chunks(2).enumerate(){let f=self.as_float(pair[0]);let lo=self.f16_bits(f,false);let x=if pair.len()==2{let f=self.as_float(pair[1]);let hi=self.f16_bits(f,false);let sh=self.s.m.i32(16);let hi=self.s.m.bin(self.cur,Bin::Shl,hi,sh);self.s.m.bin(self.cur,Bin::Or,lo,hi)}else{lo};self.write(inst,Reg::V(reg+k as u8),x,guard);}
            }else{for (k,x) in words.into_iter().enumerate(){self.write(inst,Reg::V(reg+k as u8),x,guard);}}
            return Ok(());
        }
        let r = if typed {
            if *offen || matches!(off, V::Inst(_)) || *offset != 0 {
                return Err("a typed buffer load at an offset");
            }
            if uav {
                self.s.flags |= flags::TYPED_UAV_LOADS;
            }
            let index = index.unwrap_or(self.s.m.i32(0));
            if let Some(place) = half {
                // Unsigned integers.
                self.half_views.insert(place);
                self.half_accesses += 1;
                let h = self.handle(site, src, false, (10 | u, 0x405))?;
                let i32t = self.s.t.i32;
                let ret = self.s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
                self.s.op(c, "bufferLoad.i32", Attr::ReadOnly, ret, 68, &[h, index, iu])
            } else {
                let h = self.handle(site, src, false, (10 | u, 0x409))?;
                self.s.op(
                    c,
                    "bufferLoad.f32",
                    Attr::ReadOnly,
                    self.s.t.res_ret,
                    68,
                    &[h, index, iu],
                )
            }
        } else {
            let mask = self.s.m.i8((1u8 << count) - 1);
            let align = self.s.m.i32(4);
            match index {
                Some(_) => return Err("a structured buffer of unknown stride"),
                None => {
                    let h = self.handle(site, src, false, (11 | u, 0))?;
                    self.s.op(
                        c,
                        "rawBufferLoad.f32",
                        Attr::ReadOnly,
                        self.s.t.res_ret,
                        139,
                        &[h, off, iu, mask, align],
                    )
                }
            }
        };
        let Some(Operand::Vector { reg, .. }) = *data else {
            return Err("a buffer result");
        };
        if d16 {
            // Two f16 channels per VGPR (an odd last high half 0); moving
            // halves (`halves`), the 16 bits of each as they are.
            let k16 = self.s.m.i32(16);
            for k in 0..count.div_ceil(2) {
                let mut x = None;
                for ch in (2 * k..(2 * k + 2).min(count)).rev() {
                    let f = self.s.m.extract(c, r, ch);
                    let h = if halves {
                        let low = self.s.m.i32(0xffff);
                        self.s.m.bin(c, Bin::And, f, low)
                    } else {
                        // (rounded to nearest even by the memory unit, as image d16 data)
                        self.f16_bits(f, false)
                    };
                    x = Some(match x {
                        Some(hi) => {
                            let hi = self.s.m.bin(c, Bin::Shl, hi, k16);
                            self.s.m.bin(c, Bin::Or, h, hi)
                        }
                        None => h,
                    });
                }
                self.write(inst, Reg::V(reg + k as u8), x.expect("a channel"), guard);
            }
            return Ok(());
        }
        for k in 0..count {
            let x = self.s.m.extract(c, r, k);
            // (Integers already where the load moved halves.)
            let x = if halves { x } else { self.as_int(x) };
            self.write(inst, Reg::V(reg + k as u8), x, guard);
        }
        Ok(())
    }

}

// No partial typed DXIL store mask: raw writes only after proving that the
// guest descriptor itself has exactly the requested number of FP32 channels.
fn implicit_fp32_partial(name:&str)->bool{
    matches!(name,"buffer_load_format_d16_hi_x"|"buffer_store_format_d16_hi_x"|"buffer_store_format_d16_x"|"buffer_store_format_d16_xy"|"buffer_store_format_d16_xyz"|"buffer_store_format_x"|"buffer_store_format_xy"|"buffer_store_format_xyz")
}
fn implicit_fp32_descriptor(words:[u32;2],count:u32,offset:u16)->bool{
    let w=words[1];let fmt=((w>>12)&127) as u8;
    let allowed=0xfff|(127<<12)|(3<<28);
    if w&!allowed!=0 || (w>>28)&3!=3 || !(1..=3).contains(&count) || offset%4!=0{return false;}
    let Some((bits,numeric))=buffer_format(fmt)else{return false;};
    matches!(numeric,Numeric::Float) && bits.len()==count as usize && bits.iter().all(|&x|x==32)
        && (0..count).all(|k|(w>>(3*k))&7==4+k)
        && u32::from(offset)+4*count<=words[0]
}
#[cfg(test)]
mod nte2_implicit_format_tests {
    use super::*;
    #[test]
    fn implicit_fp32_descriptor_proof(){
        for count in 1..=3u32 {let fmt=(1..=127u8).find(|&f|buffer_format(f).is_some_and(|(b,n)|matches!(n,Numeric::Float)&&b.len()==count as usize&&b.iter().all(|&x|x==32))).unwrap();
            let sel=(0..count).fold(0,|a,k|a|((4+k)<<(3*k)));let w=(3<<28)|(u32::from(fmt)<<12)|sel;
            assert!(implicit_fp32_descriptor([64,w],count,0));assert!(!implicit_fp32_descriptor([4*count-1,w],count,0));assert!(!implicit_fp32_descriptor([64,w^1],count,0));assert!(!implicit_fp32_descriptor([64,w],count,1));
        }
    }
}
