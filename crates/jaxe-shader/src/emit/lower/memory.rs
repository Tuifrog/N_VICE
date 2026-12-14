impl<'a> Lower<'a> {
    /// `lo`, `hi` plus the instruction's byte offset `off`, with the carry.
    fn address_plus(&mut self, lo: V, hi: V, off: i32) -> (V, V) {
        if off == 0 {
            return (lo, hi);
        }
        let c = self.cur;
        let i32t = self.s.t.i32;
        let k = self.s.m.i32(off as u32);
        let sum = self.s.m.bin(c, Bin::Add, lo, k);
        // Up: a carry when the sum wrapped below `lo`. Down: a borrow when
        // it wrapped above.
        let wrapped = self
            .s
            .m
            .cmp(c, if off > 0 { pred::IULT } else { pred::IUGT }, sum, lo);
        let one = self.s.m.cast(c, Cast::ZExt, wrapped, i32t);
        let hi = self.s.m.bin(c, if off > 0 { Bin::Add } else { Bin::Sub }, hi, one);
        (sum, hi)
    }

    // Unsigned register offset; carry propagates into the high address word.
    fn address_plus_unsigned(&mut self,lo:V,hi:V,offset:V)->(V,V) {
        let c=self.cur;
        let (sum,carry)=self.add_sub_carry(c,true,lo,offset,None);
        let carry=self.s.m.cast(c,Cast::ZExt,carry,self.s.t.i32);
        (sum,self.s.m.bin(c,Bin::Add,hi,carry))
    }

    /// Title memory at the 40-bit address `lo`, `hi` (`shader.rs`
    /// `SLOT_MEMORY`): the handle of the raw view of the host copy holding
    /// it and the byte in that view. A page without a copy reads zeros
    /// (and drops writes) through the null view at the first slot, and its
    /// number is left for the host, for lanes that run (`guard`). Ends in a
    /// block of its own (`self.cur`), after the note.
    fn memory(&mut self, lo: V, hi: V, guard: Option<V>) -> (V, V) {
        use super::shader::{MEMORY_FAULTS, MEMORY_PAGES, SLOT_FAULTS, SLOT_MEMORY, USER_MEMORY_BASE};
        let c = self.cur;
        let (i32t, res) = (self.s.t.i32, self.s.t.res_ret);
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (k16, k8) = (k(self, 16), k(self, 0xFF));
        let low = self.s.m.bin(c, Bin::LShr, lo, k16);
        let high = self.s.m.bin(c, Bin::And, hi, k8);
        let high = self.s.m.bin(c, Bin::Shl, high, k16);
        let page = self.s.m.bin(c, Bin::Or, low, high);
        // Inside the directory whatever the address (lanes that do not run
        // compute one too); its last entry is never filled.
        let last = k(self, MEMORY_PAGES - 1);
        let page = self
            .s
            .op(c, "binary.i32", Attr::ReadNone, i32t, 40, &[page, last]);
        let k3 = k(self, 3);
        let at = self.s.m.bin(c, Bin::Shl, page, k3);
        let directory = self.s.root_srv_handle(SLOT_MEMORY);
        let (iu, both, align) = (self.s.m.undef(i32t), self.s.m.i8(3), k(self, 4));
        let entry = self.s.op(
            c,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            res,
            139,
            &[directory, at, iu, both, align],
        );
        let (copy, start) = (self.s.m.extract(c, entry, 0), self.s.m.extract(c, entry, 1));
        let (copy, start) = (self.as_int(copy), self.as_int(start));
        // A page without a copy: its number, at a place by the number, for
        // lanes that run. Only those store: the faults are in the PC's
        // memory, and a store by every access (to the sink, dword 0, which
        // the host never reads) was a write over the bus for each node a
        // walk read. What the host reads (dwords 1 on) is the same.
        let zero = k(self, 0);
        let mut missing = self.s.m.cmp(c, pred::EQ, copy, zero);
        if let Some(g) = guard {
            missing = self.s.m.bin(c, Bin::And, missing, g);
        }
        let places = k(self, MEMORY_FAULTS - 1);
        let place = self.s.m.bin(c, Bin::URem, page, places);
        let one = k(self, 1);
        let place = self.s.m.bin(c, Bin::Add, place, one);
        let k2 = k(self, 2);
        let place = self.s.m.bin(c, Bin::Shl, place, k2);
        let faults = self.s.root_uav_handle(SLOT_FAULTS);
        let void = self.s.t.void;
        let mask = self.s.m.i8(1);
        let at = self.begin_guarded(Some(missing));
        self.s.op(
            self.cur,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            void,
            140,
            &[faults, place, iu, page, iu, iu, iu, mask, align],
        );
        self.end_guarded(at, &[]);
        // Callers go on in the block after the store (`self.cur`).
        let c = self.cur;
        let base = self.host_word(RootType::Other(USER_MEMORY_BASE), 0, 0);
        let slot = self.s.m.bin(c, Bin::Add, base, copy);
        let h = self.s.heap_handle(c, slot, false, true, (11 | 0x1000, 0));
        let k64k = k(self, 0xFFFF);
        let within = self.s.m.bin(c, Bin::And, lo, k64k);
        let byte = self.s.m.bin(c, Bin::Add, start, within);
        (h, byte)
    }

    /// `global_load_*`, `global_store_*` and `global_atomic_*` on title
    /// memory by address (`resource::MEMORY`): the address is the VGPR
    /// pair, each lane its own.
    // Promote statically addressed private scratch bytes into lane-local SSA.
    // This is not an allocation or an aperture emulator: a single straight-line
    // region, known offsets, initialized bytes and valid guest accesses only.
    fn scratch_transfer(&mut self, inst:&Inst,b:usize,i:usize)->Result<(),Why>{
        if !matches!(&self.x.native.io,StageIo::Cs(cs) if cs.rsrc2&1!=0)
            || self.x.p.blocks.len()!=1 || b!=0 || !self.x.p.blocks[0].preds.is_empty()
            || self.x.p.blocks[0].exit!=Exit::End || !self.left.is_empty()
            || self.x.p.blocks[0].insts.iter().any(|x|x.name().starts_with("flat_")||x.name().starts_with("s_scratch_")) {
            return Err("scratch promotion requires isolated straight-line compute scratch");
        }
        let Fields::Flat{dst,addr,data,saddr,offset,lds,..}=&inst.fields else{return Err("scratch operands");};
        if *lds{return Err("scratch LDS target");}
        let (store,bytes,signed,half)=scratch_transfer_shape(inst.name()).ok_or("scratch transfer shape")?;
        let base=match saddr {
            Some(Operand::Scalar{code:NULL,..})|None=>self.vgprs(inst,addr.as_ref().ok_or("scratch vector address")?,1)?[0],
            Some(op)=>self.operand(inst,op)?,
        };
        let base=self.s.m.int_value(base).ok_or("scratch address must be statically known")? as u32;
        let start=scratch_static_address(base,*offset,bytes).ok_or("scratch static promotion range")?;
        let guard=self.guard(b,i)?;let c=self.cur;
        let n=bytes.div_ceil(4) as u8;
        let mask=self.s.m.i32(255);
        if store {
            let words=self.vgprs(inst,data.as_ref().ok_or("scratch store data")?,n)?;
            if guard.is_some() && (0..bytes).any(|k|!self.scratch_bytes.contains_key(&(start+k))) {return Err("scratch predicated first initialization");}
            for k in 0..bytes {
                let shift=self.s.m.i32(8*(k%4)+if half==Some(true){16}else{0});
                let x=self.s.m.bin(c,Bin::LShr,words[(k/4) as usize],shift);
                let mut x=self.s.m.bin(c,Bin::And,x,mask);
                if let Some(g)=guard {x=self.s.m.select(c,g,x,self.scratch_bytes[&(start+k)]);}
                self.scratch_bytes.insert(start+k,x);
            }
        } else {
            let Some(Operand::Vector{reg,..})=*dst else{return Err("scratch load destination");};
            if reg.checked_add(n-1).is_none() || (0..n).any(|k|inst.write(Reg::V(reg+k)).is_none()) {return Err("scratch destination range");}
            if (0..bytes).any(|k|!self.scratch_bytes.contains_key(&(start+k))) {return Err("scratch load before definite initialization");}
            let old=if half.is_some(){Some(self.i32_of(inst.read(Reg::V(reg)).ok_or("scratch D16 old destination")?)?)}else{None};
            for word in 0..n {
                let mut x=self.s.m.i32(0);
                for k in 0..(bytes-4*u32::from(word)).min(4) {
                    let byte=self.scratch_bytes[&(start+4*u32::from(word)+k)];
                    let sh=self.s.m.i32(8*k);let v=self.s.m.bin(c,Bin::Shl,byte,sh);x=self.s.m.bin(c,Bin::Or,x,v);
                }
                if signed && bytes<4 {let sh=self.s.m.i32(32-8*bytes);x=self.s.m.bin(c,Bin::Shl,x,sh);x=self.s.m.bin(c,Bin::AShr,x,sh);}
                if let (Some(high),Some(old))=(half,old) {
                    let low=self.s.m.i32(0xffff);x=self.s.m.bin(c,Bin::And,x,low);
                    if high {let sh=self.s.m.i32(16);x=self.s.m.bin(c,Bin::Shl,x,sh);}
                    let keep=self.s.m.i32(if high{0xffff}else{0xffff0000});let prev=self.s.m.bin(c,Bin::And,old,keep);x=self.s.m.bin(c,Bin::Or,prev,x);
                }
                self.write(inst,Reg::V(reg+word),x,guard);
            }
        }
        Ok(())
    }

    fn memory_flat(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        self.memory_flat_base(inst,b,i,None)
    }
    fn memory_flat_base(&mut self, inst: &Inst, b: usize, i: usize, proven:Option<(V,V)>) -> Result<(), Why> {
        let Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            offset,
            lds,
            cache,
        } = &inst.fields
        else {
            unreachable!()
        };
        if *lds { return Err("a global load to LDS"); }
        if matches!(inst.name(),"global_load_dword_addtid"|"global_store_dword_addtid") {
            return self.global_addtid(inst,b,i);
        }
        let Some(Operand::Vector { reg: areg, .. }) = *addr else {
            return Err("a global address not in VGPRs");
        };
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let reg = areg.checked_add(k).ok_or("global address VGPR overflow")?;
            let v = inst.read(Reg::V(reg)).ok_or("a global address")?;
            l.i32_of(v)
        };
        let (lo, hi) = if let Some(base)=proven {base}else{match *saddr {
            None | Some(Operand::Scalar { code: NULL, .. }) => (word(self, 0)?, word(self, 1)?),
            Some(Operand::Scalar { code, .. }) => {
                let high = code.checked_add(1).ok_or("global scalar base overflow")?;
                let lo = self.i32_of(inst.read(Reg::S(code)).ok_or("global scalar base")?)?;
                let hi = self.i32_of(inst.read(Reg::S(high)).ok_or("global scalar base")?)?;
                let voff = word(self, 0)?;
                self.address_plus_unsigned(lo, hi, voff)
            }
            _ => return Err("a global scalar base"),
        }};
        let (lo, hi) = self.address_plus(lo, hi, i32::from(*offset));
        let guard = self.guard(b, i)?;
        let i32t = self.s.t.i32;
        let iu = self.s.m.undef(i32t);
        let name = inst.name();
        let count=|rest:&str| rest.strip_prefix("dword").and_then(|s| memory_word_count(s,true)).filter(|&n|n<=4).ok_or(name);
        if let Some(rest) = name.strip_prefix("global_load_").or_else(||name.strip_prefix("flat_load_")) {
            let Some(Operand::Vector { reg, .. }) = *dst else {
                return Err("a global load result");
            };
            if let Some((bits,signed))=global_subword(rest) {
                let d16=rest.contains("_d16");
                let old=if d16 {Some(self.i32_of(inst.read(Reg::V(reg)).ok_or("global D16 old destination")?)?)} else {None};
                let mut value=self.memory_load_subword(lo,hi,bits,signed,guard);
                if let Some(old)=old {
                    let c=self.cur;
                    let half=self.s.m.i32(0xffff);
                    value=self.s.m.bin(c,Bin::And,value,half);
                    let keep=if rest.ends_with("_hi") {
                        let sh=self.s.m.i32(16);
                        value=self.s.m.bin(c,Bin::Shl,value,sh);
                        half
                    } else {self.s.m.i32(0xffff0000)};
                    let old=self.s.m.bin(c,Bin::And,old,keep);
                    value=self.s.m.bin(c,Bin::Or,old,value);
                }
                self.write(inst,Reg::V(reg),value,guard);
                return Ok(());
            }
            let n = count(rest)?;
            if reg.checked_add(n-1).is_none() {return Err("global result VGPR overflow");}
            let words=self.memory_load_words(lo,hi,n,guard);
            for (k,x) in words.into_iter().enumerate() {
                self.write(inst,Reg::V(reg+k as u8),x,guard);
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("global_store_").or_else(||name.strip_prefix("flat_store_")) {
            let d = data.as_ref().ok_or("global store data")?;
            if let Some(bits)=match rest {"byte"|"byte_d16_hi"=>Some(8),"short"|"short_d16_hi"=>Some(16),_=>None} {
                let mut value=self.vgprs(inst,d,1)?[0];
                if rest.ends_with("_hi") {
                    let sh=self.s.m.i32(16);
                    value=self.s.m.bin(self.cur,Bin::LShr,value,sh);
                }
                self.memory_store_subword(lo,hi,bits,value,guard);
                return Ok(());
            }
            let n = count(rest)?;
            let vals = self.vgprs(inst, d, n)?;
            self.memory_store_words(lo,hi,&vals,guard);
            return Ok(());
        }
        let Some(op) = name.strip_prefix("global_atomic_").or_else(||name.strip_prefix("flat_atomic_")) else {
            return Err(name);
        };
        let d = data.as_ref().ok_or("global atomic data")?;
        if let Some(kind)=WideFloatAtomic::from_suffix(op) {
            let compare=matches!(kind,WideFloatAtomic::Compare);
            let values=self.vgprs(inst,d,if compare{4}else{2})?;
            let result=if cache.glc {let Some(Operand::Vector{reg,..})=*dst else{return Err("wide FP global result");};let hi=reg.checked_add(1).ok_or("wide FP result overflow")?;if inst.write(Reg::V(reg)).is_none()||inst.write(Reg::V(hi)).is_none(){return Err("wide FP global SSA destination");}Some((reg,hi))}else{None};
            let mode=self.wide_float_atomic_mode(kind)?;
            let (value,cmp)=self.integer_atomic_words(&values,true,compare);
            let aligned=self.atomic_address_guard(lo,true,guard);let (h,byte)=self.memory(lo,hi,Some(aligned));
            let at=self.begin_guarded(Some(aligned));let old=self.raw_atomic_float64(h,byte,value,cmp,kind,mode);
            let ty=self.s.m.int(64);let zero=self.s.m.int_const(ty,0);let old=self.end_guarded(at,&[(old,zero)])[0];
            if let Some((reg,hi))=result{let (lo,high)=self.split64(old);self.write(inst,Reg::V(reg),lo,guard);self.write(inst,Reg::V(hi),high,guard);}return Ok(());
        }
        if let Some((kind,true))=integer_memory_atomic(op) {
            let compare=matches!(kind,IntegerMemoryAtomic::Compare);
            let values=self.vgprs(inst,d,if compare {4}else{2})?;
            let result=if cache.glc {
                let Some(Operand::Vector{reg,..})=*dst else{return Err("wide global atomic destination");};
                let high=reg.checked_add(1).ok_or("wide global atomic destination overflow")?;
                if inst.write(Reg::V(reg)).is_none() || inst.write(Reg::V(high)).is_none(){return Err("wide global atomic SSA destination");}
                Some((reg,high))
            }else{None};
            let (value,cmp)=self.integer_atomic_words(&values,true,compare);
            let aligned=self.atomic_address_guard(lo,true,guard);
            let (h,byte)=self.memory(lo,hi,Some(aligned));
            let at=self.begin_guarded(Some(aligned));
            let old=self.raw_integer_atomic(h,byte,kind,true,value,cmp);
            let ty=self.s.m.int(64);
            let zero=self.s.m.int_const(ty,0);
            let old=self.end_guarded(at,&[(old,zero)])[0];
            if let Some((reg,high))=result {
                let (low,high_word)=self.split64(old);
                self.write(inst,Reg::V(reg),low,guard);
                self.write(inst,Reg::V(high),high_word,guard);
            }
            return Ok(());
        }

        if op=="csub" && !cache.glc {return Err("global csub requires GLC");}
        let vals = self.vgprs(inst, d, if matches!(op,"cmpswap"|"fcmpswap") {2} else {1})?;
        let v = vals[0];
        // With `glc` the value from before comes back, in the result
        // register the instruction names.
        let back = match (*dst, cache.glc) {
            (Some(Operand::Vector { reg, .. }), true) => Some(reg),
            _ => None,
        };
        let old = match back.and_then(|reg| inst.read(Reg::V(reg))) {
            Some(x) => self.i32_of(x)?,
            None => self.s.m.i32(0),
        };
        let flush = if op == "fcmpswap" { Some(self.atomic_compare_flush()?) } else { None };
        let aligned=self.atomic_address_guard(lo,false,guard);
        let (h, byte) = self.memory(lo, hi, Some(aligned));
        let checked=self.raw_atomic_valid(h,byte);let active=self.s.m.bin(self.cur,Bin::And,aligned,checked);
        let c = self.cur;
        // DXIL's atomic operations: add 0, and 1, or 2, xor 3, signed
        // minimum 4 and maximum 5, unsigned 6 and 7, exchange 8.
        let simple = match op {
            "add" => Some((0, v)),
            "sub" => {
                let zero = self.s.m.i32(0);
                Some((0, self.s.m.bin(c, Bin::Sub, zero, v)))
            }
            "and" => Some((1, v)),
            "or" => Some((2, v)),
            "xor" => Some((3, v)),
            "smin" => Some((4, v)),
            "smax" => Some((5, v)),
            "umin" => Some((6, v)),
            "umax" => Some((7, v)),
            "swap" => Some((8, v)),
            "fmin" | "fmax" | "cmpswap" | "fcmpswap" | "inc" | "dec" | "csub" => None,
            _ => return Err(name),
        };
        let zero=self.s.m.i32(0);let outside=if let Some(g)=guard {self.s.m.select(self.cur,g,zero,old)}else{zero};
        let at = self.begin_guarded(Some(active));
        let was = match simple {
            Some((code, x)) => {
                let code = self.s.m.i32(code);
                self.s.op(
                    self.cur,
                    "atomicBinOp.i32",
                    Attr::NoUnwind,
                    i32t,
                    78,
                    &[h, code, byte, iu, iu, x],
                )
            }
            None if matches!(op,"inc"|"dec"|"csub") =>
                self.raw_atomic_counter(h,byte,v,MemoryCounter::from_suffix(op).unwrap()),
            None if op == "fcmpswap" => self.raw_atomic_float_compare(h,byte,vals[1],v,flush.expect("float mode")),
            None if op == "cmpswap" => self.s.op(
                self.cur,"atomicCompareExchange.i32",Attr::NoUnwind,i32t,79,
                &[h,byte,iu,iu,vals[1],v]),
            None => self.raw_atomic_minmax32(h,byte,v,op=="fmax"),
        };
        let was = self.end_guarded(at, &[(was, outside)])[0];
        if let Some(reg) = back {
            self.write(inst, Reg::V(reg), was, None);
        }
        Ok(())
    }

    fn global_addtid(&mut self,inst:&Inst,b:usize,i:usize)->Result<(),Why> {
        let Fields::Flat{dst,data,saddr:Some(Operand::Scalar{code,..}),offset,..}= &inst.fields else{return Err("global addtid scalar base");};
        let code=*code;
        if code==NULL || self.s.wave_size!=Some(if self.x.native.wave64{64}else{32}) {return Err("global addtid requires a native wave and scalar base");}
        self.cross_lane(false)?;
        let high=code.checked_add(1).ok_or("global addtid base overflow")?;
        let lo=self.i32_of(inst.read(Reg::S(code)).ok_or("global addtid base")?)?;
        let hi=self.i32_of(inst.read(Reg::S(high)).ok_or("global addtid base")?)?;
        let lane=self.lane_index();let shift=self.s.m.i32(2);
        let delta=self.s.m.bin(self.cur,Bin::Shl,lane,shift);
        let (lo,hi)=self.address_plus_unsigned(lo,hi,delta);
        let (lo,hi)=self.address_plus(lo,hi,i32::from(*offset));
        let guard=self.guard(b,i)?;
        if inst.name()=="global_load_dword_addtid" {
            let Some(Operand::Vector{reg,..})=*dst else{return Err("global addtid destination");};
            if inst.write(Reg::V(reg)).is_none(){return Err("global addtid SSA destination");}
            let word=self.memory_load_words(lo,hi,1,guard)[0];self.write(inst,Reg::V(reg),word,guard);
        }else{
            let vals=self.vgprs(inst,data.as_ref().ok_or("global addtid store data")?,1)?;
            self.memory_store_words(lo,hi,&vals,guard);
        }
        Ok(())
    }

    // A batched raw access may not assume that consecutive guest pages
    // are backed by consecutive bytes of a single host resource. Preserve
    // the one-descriptor fast path for accesses wholly in one 64 KiB page.
    fn memory_load_subword(&mut self,lo:V,hi:V,bits:u32,signed:bool,guard:Option<V>)->V {
        let outer=self.begin_guarded(guard);
        let c=self.cur;
        let three=self.s.m.i32(3);
        let mask=self.s.m.i32(!3);
        let lane=self.s.m.bin(c,Bin::And,lo,three);
        let aligned=self.s.m.bin(c,Bin::And,lo,mask);
        let shift=self.s.m.bin(c,Bin::Shl,lane,three);
        let w=self.memory_raw_load(aligned,hi,1,None)[0];
        let mut x=self.s.m.bin(self.cur,Bin::LShr,w,shift);
        let zero=self.s.m.i32(0);
        if bits==16 {
            let cross=self.s.m.cmp(self.cur,pred::EQ,lane,three);
            let at=self.begin_guarded(Some(cross));
            let (l,h)=self.address_plus(aligned,hi,4);
            let next=self.memory_raw_load(l,h,1,None)[0];
            let eight=self.s.m.i32(8);
            let next=self.s.m.bin(self.cur,Bin::Shl,next,eight);
            let next=self.end_guarded(at,&[(next,zero)])[0];
            x=self.s.m.bin(self.cur,Bin::Or,x,next);
        }
        let left=self.s.m.i32(32-bits);
        let x=self.s.m.bin(self.cur,Bin::Shl,x,left);
        let x=self.s.m.bin(self.cur,if signed {Bin::AShr}else{Bin::LShr},x,left);
        self.end_guarded(outer,&[(x,zero)])[0]
    }

    // RAW UAV getDimensions reports bytes, not elements. Avoid a CAS loop
    // on an invalid/unaligned address (including a null zero-size view).
    fn raw_atomic_valid(&mut self,h:V,byte:V)->V {
        self.raw_atomic_valid_width(h,byte,4)
    }

    fn raw_atomic_valid_width(&mut self,h:V,byte:V,width:u32)->V {
        self.raw_range_valid(h,byte,width,width)
    }
    fn raw_range_valid(&mut self,h:V,byte:V,width:u32,alignment:u32)->V {
        let c=self.cur;
        let i32t=self.s.t.i32;
        let iu=self.s.m.undef(i32t);
        let dims=self.s.m.named_struct("dx.types.Dimensions",vec![i32t;4]);
        let d=self.s.op(c,"getDimensions",Attr::ReadOnly,dims,72,&[h,iu]);
        let bytes=self.s.m.extract(c,d,0);
        let zero=self.s.m.i32(0);
        let four=self.s.m.i32(width);
        let three=self.s.m.i32(alignment-1);
        let enough=self.s.m.cmp(c,pred::IUGE,bytes,four);
        let last=self.s.m.bin(c,Bin::Sub,bytes,four);
        let fits=self.s.m.cmp(c,pred::IULE,byte,last);
        let low=self.s.m.bin(c,Bin::And,byte,three);
        let aligned=self.s.m.cmp(c,pred::EQ,low,zero);
        let valid=self.s.m.bin(c,Bin::And,enough,fits);
        let valid=self.s.m.bin(c,Bin::And,valid,aligned);
        // shader::op clamps larger raw offsets. Reject them before CAS
        // rather than operating on the clamped address by accident.
        let max=self.s.m.i32(0x7fff_ffc0);
        let supported=self.s.m.cmp(c,pred::IULE,byte,max);
        self.s.m.bin(c,Bin::And,valid,supported)
    }

    // A wide atomic must be one native i64 transaction, never two i32s.
    // These raw handles are heap UAVs; device support for heap int64 atomics
    // is required for the wide path. Check the full access and alignment.
    fn raw_integer_atomic(&mut self,h:V,byte:V,op:IntegerMemoryAtomic,wide:bool,data:V,compare:Option<V>)->V {
        let valid=self.raw_atomic_valid_width(h,byte,if wide {8}else{4});
        let at=self.begin_guarded(Some(valid));
        let ty=if wide { self.s.flags|=flags::INT64|flags::ATOMIC_HEAP64; self.s.m.int(64) }else{self.s.t.i32};
        let bin=if wide {"atomicBinOp.i64"}else{"atomicBinOp.i32"};
        let cas=if wide {"atomicCompareExchange.i64"}else{"atomicCompareExchange.i32"};
        let zero=self.s.m.int_const(ty,0);
        let iu=self.s.m.undef(self.s.t.i32);
        let old=match op {
            IntegerMemoryAtomic::Compare=>self.s.op(self.cur,cas,Attr::NoUnwind,ty,79,&[h,byte,iu,iu,compare.expect("integer atomic comparand"),data]),
            IntegerMemoryAtomic::Counter(counter)=>{
                let pre=self.cur;
                let or=self.s.m.i32(2);
                let init=self.s.op(pre,bin,Attr::NoUnwind,ty,78,&[h,or,byte,iu,iu,zero]);
                let (lp,exit)=(self.s.m.new_block(),self.s.m.new_block());
                self.s.m.terminate(pre,Term::Br(lp));self.cur=lp;
                let old=self.s.m.phi(lp,ty);
                let one=self.s.m.int_const(ty,1);
                let wanted=match counter {
                    MemoryCounter::Inc=>{
                        let wrap=self.s.m.cmp(lp,pred::IUGE,old,data);
                        let next=self.s.m.bin(lp,Bin::Add,old,one);
                        self.s.m.select(lp,wrap,zero,next)
                    }
                    // CSUB is a 32-bit opcode; the wide decoder never
                    // produces it. Retain the saturating rule defensively.
                    MemoryCounter::Csub=>{
                        let enough=self.s.m.cmp(lp,pred::IUGE,old,data);
                        let sub=self.s.m.bin(lp,Bin::Sub,old,data);
                        self.s.m.select(lp,enough,sub,zero)
                    }
                    MemoryCounter::Dec=>{
                        let empty=self.s.m.cmp(lp,pred::EQ,old,zero);
                        let high=self.s.m.cmp(lp,pred::IUGT,old,data);
                        let wrap=self.s.m.bin(lp,Bin::Or,empty,high);
                        let next=self.s.m.bin(lp,Bin::Sub,old,one);
                        self.s.m.select(lp,wrap,data,next)
                    }
                };
                let prev=self.s.op(lp,cas,Attr::NoUnwind,ty,79,&[h,byte,iu,iu,old,wanted]);
                let done=self.s.m.cmp(lp,pred::EQ,prev,old);
                self.s.m.set_phi(old,vec![(init,pre),(prev,lp)]);
                self.s.m.terminate(lp,Term::CondBr(done,exit,lp));self.cur=exit;
                old
            }
            IntegerMemoryAtomic::Simple(code,subtract)=>{
                let data=if subtract {self.s.m.bin(self.cur,Bin::Sub,zero,data)}else{data};
                let code=self.s.m.i32(code);
                self.s.op(self.cur,bin,Attr::NoUnwind,ty,78,&[h,code,byte,iu,iu,data])
            }
        };
        self.end_guarded(at,&[(old,zero)])[0]
    }

    fn integer_atomic_words(&mut self,values:&[V],wide:bool,compare:bool)->(V,Option<V>) {
        let v=if wide {self.join64(values[0],values[1])}else{values[0]};
        let cmp=if compare {Some(if wide {self.join64(values[2],values[3])}else{values[1]})}else{None};
        (v,cmp)
    }

    // Guest addresses must be naturally aligned independently of the host
    // page's placement. This also prevents crossing the 64 KiB page.
    fn atomic_address_guard(&mut self,lo:V,wide:bool,guard:Option<V>)->V {
        let mask=self.s.m.i32(if wide {7}else{3});
        let low=self.s.m.bin(self.cur,Bin::And,lo,mask);
        let zero=self.s.m.i32(0);
        let aligned=self.s.m.cmp(self.cur,pred::EQ,low,zero);
        match guard {Some(g)=>self.s.m.bin(self.cur,Bin::And,g,aligned),None=>aligned}
    }

    fn atomic_compare_flush(&self)->Result<bool,Why> {
        Ok(self.float_mode.field(4,1).ok_or("unknown atomic FP32 input denormal mode")? == 0)
    }

    fn atomic_float_candidate(&mut self,old:V,compare:V,data:V,flush:bool)->V {
        atomic_float_choice(&mut Scalar32Dxil{module:&mut self.s.m,block:self.cur},old,compare,data,flush)
    }

    fn wide_float_atomic_mode(&self,kind:WideFloatAtomic)->Result<bool,Why> {
        let flush=self.float_mode.field(6,1).ok_or("unknown atomic FP64 input denormal mode")?==0;
        if !matches!(kind,WideFloatAtomic::Compare) && (flush || self.float_mode.field(7,1)!=Some(1)){return Err("atomic FP64 minmax denormal mode");}
        Ok(flush)
    }
    fn atomic_float64_candidate(&mut self,old:V,data:V,cmp:Option<V>,kind:WideFloatAtomic,flush:bool)->V {
        let a=self.split64(old);let b=self.split64(data);
        match kind {
            WideFloatAtomic::Compare=>{
                let v=self.split64(cmp.expect("FP64 atomic comparand"));
                let equal=float64_compare(&mut Scalar32Dxil{module:&mut self.s.m,block:self.cur},Relation::Eq,a,v,flush).expect("ordered equality");
                self.s.m.select(self.cur,equal,data,old)
            }
            WideFloatAtomic::Min|WideFloatAtomic::Max=>{
                // Data has NaN priority, as with the LDS FP32 min/max policy.
                let mut e=Scalar32Dxil{module:&mut self.s.m,block:self.cur};
                let (lo,hi)=f64_minmax(&mut e,b,a,matches!(kind,WideFloatAtomic::Max),true);
                let ac=float64_class(&mut e,a.0,a.1);let bc=float64_class(&mut e,b.0,b.1);let one=e.word(1);
                let aq=e.cmp(pred::EQ,ac,one);let bq=e.cmp(pred::EQ,bc,one);let both=e.and_condition(aq,bq);
                let lo=e.select(both,b.0,lo);let hi=e.select(both,b.1,hi);self.join64(lo,hi)
            }
        }
    }
    fn raw_atomic_float64(&mut self,h:V,byte:V,data:V,cmp:Option<V>,kind:WideFloatAtomic,flush:bool)->V {
        let valid=self.raw_atomic_valid_width(h,byte,8);let at=self.begin_guarded(Some(valid));
        self.s.flags|=flags::INT64|flags::ATOMIC_HEAP64;
        let pre=self.cur;let ty=self.s.m.int(64);let zero=self.s.m.int_const(ty,0);let iu=self.s.m.undef(self.s.t.i32);let or=self.s.m.i32(2);
        let init=self.s.op(pre,"atomicBinOp.i64",Attr::NoUnwind,ty,78,&[h,or,byte,iu,iu,zero]);
        let (lp,exit)=(self.s.m.new_block(),self.s.m.new_block());self.s.m.terminate(pre,Term::Br(lp));self.cur=lp;let old=self.s.m.phi(lp,ty);
        let new=self.atomic_float64_candidate(old,data,cmp,kind,flush);
        let prev=self.s.op(lp,"atomicCompareExchange.i64",Attr::NoUnwind,ty,79,&[h,byte,iu,iu,old,new]);
        let done=self.s.m.cmp(lp,pred::EQ,prev,old);self.s.m.set_phi(old,vec![(init,pre),(prev,lp)]);self.s.m.terminate(lp,Term::CondBr(done,exit,lp));self.cur=exit;
        self.end_guarded(at,&[(old,zero)])[0]
    }

    fn raw_atomic_float_compare(&mut self,h:V,byte:V,compare:V,data:V,flush:bool)->V {
        let valid=self.raw_atomic_valid(h,byte);
        let at=self.begin_guarded(Some(valid));
        let pre=self.cur;
        let i32t=self.s.t.i32;
        let iu=self.s.m.undef(i32t);
        let zero=self.s.m.i32(0);
        let or=self.s.m.i32(2);
        let init=self.s.op(pre,"atomicBinOp.i32",Attr::NoUnwind,i32t,78,&[h,or,byte,iu,iu,zero]);
        let (lp,exit)=(self.s.m.new_block(),self.s.m.new_block());
        self.s.m.terminate(pre,Term::Br(lp));
        self.cur=lp;
        let old=self.s.m.phi(lp,i32t);
        let new=self.atomic_float_candidate(old,compare,data,flush);
        let prev=self.s.op(lp,"atomicCompareExchange.i32",Attr::NoUnwind,i32t,79,&[h,byte,iu,iu,old,new]);
        let done=self.s.m.cmp(lp,pred::EQ,prev,old);
        self.s.m.set_phi(old,vec![(init,pre),(prev,lp)]);
        self.s.m.terminate(lp,Term::CondBr(done,exit,lp));
        self.cur=exit;
        self.end_guarded(at,&[(old,zero)])[0]
    }

    fn raw_atomic_counter(&mut self,h:V,byte:V,data:V,op:MemoryCounter)->V {
        self.raw_atomic_update32(h,byte,data,RawUpdate32::Counter(op))
    }

    fn raw_atomic_minmax32(&mut self,h:V,byte:V,data:V,max:bool)->V {
        self.raw_atomic_update32(h,byte,data,RawUpdate32::MinMax(max))
    }

    // Return the value observed by the successful transaction, not a failed
    // CAS. All callers use a raw UAV, and bounds are checked before entering.
    fn raw_atomic_update32(&mut self,h:V,byte:V,data:V,op:RawUpdate32)->V {
        let valid=self.raw_atomic_valid(h,byte);
        let i32t=self.s.t.i32;
        let iu=self.s.m.undef(i32t);
        let zero=self.s.m.i32(0);
        let at=self.begin_guarded(Some(valid));
        let pre=self.cur;
        let or=self.s.m.i32(2);
        let init=self.s.op(pre,"atomicBinOp.i32",Attr::NoUnwind,i32t,78,&[h,or,byte,iu,iu,zero]);
        let (lp,exit)=(self.s.m.new_block(),self.s.m.new_block());
        self.s.m.terminate(pre,Term::Br(lp));
        let old=self.s.m.phi(lp,i32t);
        self.cur=lp;
        let new=match op {
            RawUpdate32::Counter(counter)=>self.counter_next(lp,old,data,counter),
            RawUpdate32::MinMax(max)=>self.lds_float_pick(old,data,max),
        };
        let prev=self.s.op(lp,"atomicCompareExchange.i32",Attr::NoUnwind,i32t,79,&[h,byte,iu,iu,old,new]);
        let done=self.s.m.cmp(lp,pred::EQ,prev,old);
        self.s.m.set_phi(old,vec![(init,pre),(prev,lp)]);
        self.s.m.terminate(lp,Term::CondBr(done,exit,lp));
        self.cur=exit;
        self.end_guarded(at,&[(old,zero)])[0]
    }

    fn counter_next(&mut self,c:usize,old:V,data:V,op:MemoryCounter)->V {
        let zero=self.s.m.i32(0);
        let one=self.s.m.i32(1);
        match op {
            MemoryCounter::Csub=>conditional_sub_or_wrap(&mut Scalar32Dxil{module:&mut self.s.m,block:c},old,data,zero),
            MemoryCounter::Inc=>{
                let wrap=self.s.m.cmp(c,pred::IUGE,old,data);
                let plus=self.s.m.bin(c,Bin::Add,old,one);
                self.s.m.select(c,wrap,zero,plus)
            }
            MemoryCounter::Dec=>{
                let empty=self.s.m.cmp(c,pred::EQ,old,zero);
                let above=self.s.m.cmp(c,pred::IUGT,old,data);
                let wrap=self.s.m.bin(c,Bin::Or,empty,above);
                let minus=self.s.m.bin(c,Bin::Sub,old,one);
                self.s.m.select(c,wrap,data,minus)
            }
        }
    }

    // Single masked CAS per affected dword, preserving concurrent writes to
    // other bytes. A straddling halfword is two separate word transactions.
    fn raw_masked_store(&mut self,h:V,byte:V,keep:V,set:V) {
        let i32t=self.s.t.i32;
        let iu=self.s.m.undef(i32t);
        let zero=self.s.m.i32(0);
        let op_or=self.s.m.i32(2);
        let pre=self.cur;
        let init=self.s.op(pre,"atomicBinOp.i32",Attr::NoUnwind,i32t,78,&[h,op_or,byte,iu,iu,zero]);
        let (lp,exit)=(self.s.m.new_block(),self.s.m.new_block());
        self.s.m.terminate(pre,Term::Br(lp));
        let old=self.s.m.phi(lp,i32t);
        let kept=self.s.m.bin(lp,Bin::And,old,keep);
        let new=self.s.m.bin(lp,Bin::Or,kept,set);
        let prev=self.s.op(lp,"atomicCompareExchange.i32",Attr::NoUnwind,i32t,79,&[h,byte,iu,iu,old,new]);
        let done=self.s.m.cmp(lp,pred::EQ,prev,old);
        self.s.m.set_phi(old,vec![(init,pre),(prev,lp)]);
        self.s.m.terminate(lp,Term::CondBr(done,exit,lp));
        self.cur=exit;
    }

    fn memory_store_subword(&mut self,lo:V,hi:V,bits:u32,value:V,guard:Option<V>) {
        let outer=self.begin_guarded(guard);
        let c=self.cur;
        let three=self.s.m.i32(3);
        let align=self.s.m.i32(!3);
        let lane=self.s.m.bin(c,Bin::And,lo,three);
        let base=self.s.m.bin(c,Bin::And,lo,align);
        let shift=self.s.m.bin(c,Bin::Shl,lane,three);
        let mask=self.s.m.i32((1u32<<bits)-1);
        let value=self.s.m.bin(c,Bin::And,value,mask);
        let set=self.s.m.bin(c,Bin::Shl,value,shift);
        let clear=self.s.m.bin(c,Bin::Shl,mask,shift);
        let all=self.s.m.i32(u32::MAX);
        let keep=self.s.m.bin(c,Bin::Xor,clear,all);
        let (h,byte)=self.memory(base,hi,None);
        self.raw_masked_store(h,byte,keep,set);
        if bits==16 {
            let cross=self.s.m.cmp(self.cur,pred::EQ,lane,three);
            let at=self.begin_guarded(Some(cross));
            let (l,h)=self.address_plus(base,hi,4);
            let (h,byte)=self.memory(l,h,None);
            let eight=self.s.m.i32(8);
            let set=self.s.m.bin(self.cur,Bin::LShr,value,eight);
            let keep=self.s.m.i32(0xffffff00);
            self.raw_masked_store(h,byte,keep,set);
            self.end_guarded(at,&[]);
        }
        self.end_guarded(outer,&[]);
    }

    fn memory_words_fit(&mut self,lo:V,n:u8)->V {
        let c=self.cur;
        let mask=self.s.m.i32(0xffff);
        let within=self.s.m.bin(c,Bin::And,lo,mask);
        let limit=self.s.m.i32(memory_last_start(n));
        self.s.m.cmp(c,pred::IULE,within,limit)
    }

    fn memory_raw_load(&mut self,lo:V,hi:V,n:u8,guard:Option<V>)->Vec<V> {
        let (h,byte)=self.memory(lo,hi,guard);
        let c=self.cur;
        let (iu,mask,align)=(self.s.m.undef(self.s.t.i32),self.s.m.i8((1u8<<n)-1),self.s.m.i32(4));
        let r=self.s.op(c,"rawBufferLoad.f32",Attr::ReadOnly,self.s.t.res_ret,139,&[h,byte,iu,mask,align]);
        (0..n).map(|k| {
            let x=self.s.m.extract(c,r,u32::from(k));
            self.as_int(x)
        }).collect()
    }

    fn memory_load_words(&mut self,lo:V,hi:V,n:u8,guard:Option<V>)->Vec<V> {
        debug_assert!((1..=4).contains(&n));
        if n==1 {return self.memory_raw_load(lo,hi,n,guard);}
        let fits=self.memory_words_fit(lo,n);
        let (fast,split,join)=(self.s.m.new_block(),self.s.m.new_block(),self.s.m.new_block());
        self.s.m.terminate(self.cur,Term::CondBr(fits,fast,split));
        self.cur=fast;
        let a=self.memory_raw_load(lo,hi,n,guard);
        let fast_end=self.cur;
        self.s.m.terminate(fast_end,Term::Br(join));
        self.cur=split;
        let mut b=Vec::with_capacity(usize::from(n));
        for k in 0..n {
            let (l,h)=self.address_plus(lo,hi,4*i32::from(k));
            b.push(self.memory_raw_load(l,h,1,guard)[0]);
        }
        let split_end=self.cur;
        self.s.m.terminate(split_end,Term::Br(join));
        self.cur=join;
        a.into_iter().zip(b).map(|(a,b)| {
            let v=self.s.m.phi(join,self.s.t.i32);
            self.s.m.set_phi(v,vec![(a,fast_end),(b,split_end)]);
            v
        }).collect()
    }

    fn memory_raw_store(&mut self,lo:V,hi:V,values:&[V],guard:Option<V>) {
        let (h,byte)=self.memory(lo,hi,guard);
        let iu=self.s.m.undef(self.s.t.i32);
        let mut args=vec![h,byte,iu];
        args.extend_from_slice(values);
        args.resize(7,iu);
        args.push(self.s.m.i8((1u8<<values.len())-1));
        args.push(self.s.m.i32(4));
        let at=self.begin_guarded(guard);
        self.s.op(self.cur,"rawBufferStore.i32",Attr::NoUnwind,self.s.t.void,140,&args);
        self.end_guarded(at,&[]);
    }

    fn memory_store_words(&mut self,lo:V,hi:V,values:&[V],guard:Option<V>) {
        debug_assert!((1..=4).contains(&values.len()));
        if values.len()==1 {self.memory_raw_store(lo,hi,values,guard);return;}
        let fits=self.memory_words_fit(lo,values.len() as u8);
        let (fast,split,join)=(self.s.m.new_block(),self.s.m.new_block(),self.s.m.new_block());
        self.s.m.terminate(self.cur,Term::CondBr(fits,fast,split));
        self.cur=fast;
        self.memory_raw_store(lo,hi,values,guard);
        self.s.m.terminate(self.cur,Term::Br(join));
        self.cur=split;
        for (k,&v) in values.iter().enumerate() {
            let (l,h)=self.address_plus(lo,hi,4*k as i32);
            self.memory_raw_store(l,h,&[v],guard);
        }
        self.s.m.terminate(self.cur,Term::Br(join));
        self.cur=join;
    }

    fn validate_smem_destination(inst:&Inst,code:u8,count:u8)->Result<(),Why> {
        if !smem_destination_shape(code,count) || (0..count).any(|k|inst.write(Reg::S(code+k)).is_none()) {
            return Err("scalar memory destination range or alignment");
        }
        Ok(())
    }

    // Uniform scalar descriptor stores. Validate the full vector before
    // publishing any word; only one host lane represents a guest wave.
    fn scalar_buffer_store(&mut self,inst:&Inst,site:Site)->Result<(),Why> {
        let Fields::Smem{data:Some(Operand::Scalar{code,..}),offset,soffset,..}=inst.fields else{return Err("scalar buffer store fields");};
        let n=memory_word_count(inst.name().strip_prefix("s_buffer_store_dword").ok_or("scalar buffer store opcode")?,false).filter(|&n|n<=4).ok_or("scalar buffer store width")?;
        if self.s.threads.is_none() || self.s.mesh.is_some() || !self.left.is_empty() || self.cur_site.0!=0 || self.s.wave_size!=Some(if self.x.native.wave64{64}else{32}) {return Err("scalar buffer store requires native compute wave at entry");}
        if code>=crate::ir::PARKED || !smem_destination_shape(code,n) || offset<0 {return Err("scalar buffer store operands");}
        let src=self.descriptors.get(&(site,false)).copied().ok_or("untracked scalar store descriptor")?;
        if !matches!(src,Source::Loaded{load,..} if !self.x.res.waterfall.loads.contains(load)) || !self.used_kind(src).is_some_and(|u|u.kind==ResourceType::Uav && u.stride==1) {return Err("scalar buffer store needs uniform raw heap UAV");}
        let mut values=Vec::new();for k in 0..n {values.push(self.i32_of(inst.read(Reg::S(code+k)).ok_or("scalar buffer store source")?)?);}
        let so=if matches!(soffset,Operand::Scalar{code:NULL,..}) {self.s.m.i32(0)}else{self.operand(inst,&soffset)?};
        let imm=self.s.m.i32(offset as u32);let c=self.cur;let off=self.s.m.bin(c,Bin::Add,so,imm);
        let mut nowrap=self.s.m.cmp(c,pred::IUGE,off,so);
        let mask=self.s.m.i32(!3u32);let off=self.s.m.bin(c,Bin::And,off,mask);
        let h=self.handle(site,src,false,(0x100b,0))?;
        let byte=match self.view_shift(src)?{Some(shift)=>{let byte=self.s.m.bin(self.cur,Bin::Add,off,shift);let valid=self.s.m.cmp(self.cur,pred::IUGE,byte,off);nowrap=self.s.m.bin(self.cur,Bin::And,nowrap,valid);byte},None=>off};
        let fits=self.raw_range_valid(h,byte,4*u32::from(n),4);
        self.s.flags|=flags::WAVE_OPS;
        let first=self.s.op(self.cur,"waveIsFirstLane",Attr::ReadOnly,self.s.t.i1,110,&[]);
        let valid=self.s.m.bin(self.cur,Bin::And,nowrap,fits);let valid=self.s.m.bin(self.cur,Bin::And,valid,first);
        let iu=self.s.m.undef(self.s.t.i32);let mut args=vec![h,byte,iu];args.extend(values);args.resize(7,iu);
        args.push(self.s.m.i8((1u8<<n)-1));args.push(self.s.m.i32(4));
        let at=self.begin_guarded(Some(valid));self.s.op(self.cur,"rawBufferStore.i32",Attr::NoUnwind,self.s.t.void,140,&args);self.end_guarded(at,&[]);
        Ok(())
    }

    fn scalar_atomic(&mut self,inst:&Inst,site:Site)->Result<(),Why> {
        let Fields::Smem {data:Some(Operand::Scalar{code,..}),base:Operand::Scalar{code:base,..},offset,soffset,cache}=inst.fields else{return Err("scalar atomic fields");};
        let (suffix,buffer)=if let Some(op)=inst.name().strip_prefix("s_buffer_atomic_"){(op,true)}else{(inst.name().strip_prefix("s_atomic_").ok_or("scalar atomic opcode")?,false)};
        let (kind,wide)=integer_memory_atomic(suffix).ok_or("scalar atomic operation")?;
        let compare=matches!(kind,IntegerMemoryAtomic::Compare);
        let words=if wide {2}else{1};let count=words*if compare{2}else{1};
        if self.s.threads.is_none() || self.s.mesh.is_some() || !self.left.is_empty()
            || self.cur_site.0!=0 || self.s.wave_size!=Some(if self.x.native.wave64{64}else{32}) {
            return Err("scalar atomic requires a native compute wave at entry");
        }
        if code>=crate::ir::PARKED || !smem_destination_shape(code,count) {return Err("scalar atomic data range");}
        if cache.glc {Self::validate_smem_destination(inst,code,words)?;}
        let mut vals=Vec::new();
        for k in 0..count {vals.push(self.i32_of(inst.read(Reg::S(code+k)).ok_or("scalar atomic data")?)?);}
        let (value,cmp)=self.integer_atomic_words(&vals,wide,compare);
        let mask=self.s.m.i32(!3u32);
        let so=if matches!(soffset,Operand::Scalar{code:NULL,..}) {self.s.m.i32(0)}else{self.operand(inst,&soffset)?};
        let so=if buffer{so}else{self.s.m.bin(self.cur,Bin::And,so,mask)};
        let imm=self.s.m.i32(offset as u32);
        self.s.flags|=flags::WAVE_OPS;
        let first=self.s.op(self.cur,"waveIsFirstLane",Attr::ReadOnly,self.s.t.i1,110,&[]);
        let (h,byte,active)=if buffer {
            if offset<0 {return Err("negative scalar buffer atomic offset");}
            let src=self.descriptors.get(&(site,false)).copied().ok_or("untracked scalar atomic descriptor")?;
            if !matches!(src,Source::Loaded{load,..} if !self.x.res.waterfall.loads.contains(load)) || !self.used_kind(src).is_some_and(|u|u.kind==ResourceType::Uav && u.stride==1) {
                return Err("scalar buffer atomic needs a uniform raw heap UAV");
            }
            let off=self.s.m.bin(self.cur,Bin::Add,so,imm);
            let no_wrap=self.s.m.cmp(self.cur,pred::IUGE,off,so);
            let active=self.s.m.bin(self.cur,Bin::And,first,no_wrap);
            let off=self.s.m.bin(self.cur,Bin::And,off,mask);
            let active=self.atomic_address_guard(off,wide,Some(active));
            let h=self.handle(site,src,false,(0x100b,0))?;
            let (byte,active)=match self.view_shift(src)? {
                Some(shift)=>{
                    let byte=self.s.m.bin(self.cur,Bin::Add,off,shift);
                    let nowrap=self.s.m.cmp(self.cur,pred::IUGE,byte,off);
                    let active=self.s.m.bin(self.cur,Bin::And,active,nowrap);
                    (byte,active)
                }
                None=>(off,active),
            };
            (h,byte,active)
        }else{
            if !self.scalar.get(&site).is_some_and(|a|a.param==MEMORY){return Err("scalar atomic needs tracked paged title memory");}
            let high=base.checked_add(1).ok_or("scalar atomic base overflow")?;
            let lo=self.i32_of(inst.read(Reg::S(base)).ok_or("scalar atomic base")?)?;
            let hi=self.i32_of(inst.read(Reg::S(high)).ok_or("scalar atomic base")?)?;
            let lo=self.s.m.bin(self.cur,Bin::And,lo,mask);
            let (lo,hi)=self.address_plus_unsigned(lo,hi,so);
            let (lo,hi)=self.address_plus(lo,hi,smem_aligned_imm(offset));
            let active=self.atomic_address_guard(lo,wide,Some(first));
            let (h,byte)=self.memory(lo,hi,Some(active));
            (h,byte,active)
        };
        let at=self.begin_guarded(Some(active));
        let old=self.raw_integer_atomic(h,byte,kind,wide,value,cmp);
        let ty=if wide{self.s.m.int(64)}else{self.s.t.i32};
        let zero=self.s.m.int_const(ty,0);
        let old=self.end_guarded(at,&[(old,zero)])[0];
        if cache.glc {
            let (lo,hi)=if wide{self.split64(old)}else{(old,old)};
            for (k,v) in [lo,hi].into_iter().take(words as usize).enumerate(){
                let v=self.s.op(self.cur,"waveReadLaneFirst.i32",Attr::NoUnwind,self.s.t.i32,118,&[v]);
                self.write(inst,Reg::S(code+k as u8),v,None);
            }
        }
        Ok(())
    }

    /// `s_load_dword*` from title memory by address (`resource::MEMORY`):
    /// the SGPR pair plus the instruction's offsets.
    fn memory_smem(&mut self, inst: &Inst) -> Result<(), Why> {
        let Fields::Smem {
            data: Some(Operand::Scalar { code, .. }),
            base: Operand::Scalar { code: base, .. },
            offset,
            soffset,
            ..
        } = inst.fields
        else {
            return Err("a scalar load from memory");
        };
        let (store,count)=smem_address_transfer(inst.name()).ok_or("a scalar memory access by address")?;
        let scratch=inst.name().starts_with("s_scratch_");
        if scratch && (!matches!(&self.x.native.io,StageIo::Cs(cs) if cs.rsrc2&1!=0)
            || self.s.wave_size!=Some(64) || !self.x.native.wave64 || self.x.p.blocks.iter().flat_map(|b|&b.insts).any(|i|i.name().starts_with("scratch_")||i.name().starts_with("flat_"))) {
            return Err("legacy scalar scratch requires tracked wave64 aperture without vector aliasing");
        }
        let values=if store {
            // SGPR stores execute once per guest wave, not once per EXEC lane.
            // Admit only native-sized compute waves at the entry block, without
            // stripped branches. Split waves need an explicit scalar rendezvous.
            if self.s.threads.is_none() || self.s.mesh.is_some() || !self.left.is_empty()
                || self.cur_site.0 != 0 || self.s.wave_size != Some(if self.x.native.wave64 {64}else{32}) {
                return Err("scalar store requires a native compute wave at entry");
            }
            if !smem_destination_shape(code,count) || code>=crate::ir::PARKED {
                return Err("scalar store source range or alignment");
            }
            let mut values=Vec::with_capacity(count as usize);
            for k in 0..count {
                values.push(self.i32_of(inst.read(Reg::S(code+k)).ok_or("scalar store data")?)?);
            }
            Some(values)
        } else {
            Self::validate_smem_destination(inst,code,count)?;
            None
        };
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let reg=base.checked_add(k).ok_or("scalar memory base overflow")?;
            let v = inst.read(Reg::S(reg)).ok_or("an address not in SGPRs")?;
            l.i32_of(v)
        };
        let (mut lo, mut hi) = (word(self, 0)?, word(self, 1)?);
        // SMEM consumes dword-aligned base and byte offsets. Align the
        // offsets independently before adding (including negative IMM21).
        let mask=self.s.m.i32(!3u32);
        lo=self.s.m.bin(self.cur,Bin::And,lo,mask);
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let so=self.operand(inst,&soffset)?;
            let so=self.s.m.bin(self.cur,Bin::And,so,mask);
            if scratch {
                let c=self.cur;let six=self.s.m.i32(6);let twenty_six=self.s.m.i32(26);
                let low=self.s.m.bin(c,Bin::Shl,so,six);let high=self.s.m.bin(c,Bin::LShr,so,twenty_six);
                (lo,hi)=self.address_plus_unsigned(lo,hi,low);hi=self.s.m.bin(c,Bin::Add,hi,high);
            }else{(lo,hi)=self.address_plus_unsigned(lo,hi,so);}
        }
        let (lo,hi)=self.address_plus(lo,hi,smem_aligned_imm(offset));
        if let Some(values)=values {
            self.s.flags |= flags::WAVE_OPS;
            let first=self.s.op(self.cur,"waveIsFirstLane",Attr::ReadOnly,self.s.t.i1,110,&[]);
            self.memory_store_words(lo,hi,&values,Some(first));
            return Ok(());
        }
        for first in (0..count).step_by(4) {
            let n=(count-first).min(4);
            let (lo,hi)=self.address_plus(lo,hi,4*i32::from(first));
            for (k,x) in self.memory_load_words(lo,hi,n,None).into_iter().enumerate() {
                self.write(inst,Reg::S(code+first+k as u8),x,None);
            }
        }
        Ok(())
    }

}


#[derive(Clone,Copy)]
enum WideFloatAtomic {Compare,Min,Max}
impl WideFloatAtomic {
    fn from_suffix(s:&str)->Option<Self>{Some(match s{"fcmpswap_x2"=>Self::Compare,"fmin_x2"=>Self::Min,"fmax_x2"=>Self::Max,_=>return None})}
}

// Comparison keys never replace the original bits. A failed compare
// retains the actual memory word, including signed zero and NaN payloads.
fn atomic_float_choice<E:Scalar32Emitter>(e:&mut E,old:E::Word,compare:E::Word,data:E::Word,flush:bool)->E::Word {
    let equal=float_word_compare(e,Relation::Eq,old,compare,false,flush).expect("ordered equality");
    e.select(equal,data,old)
}

#[derive(Clone,Copy,Debug,PartialEq,Eq)]
enum MemoryCounter { Inc, Dec, Csub }
#[derive(Clone,Copy)]
enum RawUpdate32 { Counter(MemoryCounter), MinMax(bool) }

// DS_WRAP uses an alternate addend; CSUB uses zero instead of that sum.
// Keep the predicates unsigned even for values with bit 31 set.
fn conditional_sub_or_wrap<E:Scalar32Emitter>(e:&mut E,old:E::Word,data:E::Word,fallback:E::Word)->E::Word {
    let enough=e.cmp(pred::IUGE,old,data);
    let sub=e.bin(Bin::Sub,old,data);
    e.select(enough,sub,fallback)
}
impl MemoryCounter {
    fn from_suffix(s:&str)->Option<Self> {
        match s { "inc"=>Some(Self::Inc),"dec"=>Some(Self::Dec),"csub"=>Some(Self::Csub),_=>None }
    }
}
fn smem_destination_shape(code:u8,count:u8)->bool {
    if !matches!(count,1|2|4|8|16) {return false;}
    let start=u16::from(code);
    let end=start+u16::from(count);
    // Parked scalars are compiler-created temporaries, not machine SDATA.
    if code>=crate::ir::PARKED {return end<=256;}
    let alignment=u16::from(count.min(4));
    start%alignment==0 && end<=108 && (start<106 && end<=106 || start>=106)
}

#[derive(Clone,Copy)]
enum IntegerMemoryAtomic {Simple(u32,bool), Compare, Counter(MemoryCounter)}
fn integer_memory_atomic(suffix:&str)->Option<(IntegerMemoryAtomic,bool)> {
    use IntegerMemoryAtomic::*;
    let (op,wide)=suffix.strip_suffix("_x2").map_or((suffix,false),|s|(s,true));
    let op=match op {
        "add"=>Simple(0,false),"sub"=>Simple(0,true),"and"=>Simple(1,false),"or"=>Simple(2,false),"xor"=>Simple(3,false),
        "smin"=>Simple(4,false),"smax"=>Simple(5,false),"umin"=>Simple(6,false),"umax"=>Simple(7,false),"swap"=>Simple(8,false),
        "cmpswap"=>Compare,"inc"=>Counter(MemoryCounter::Inc),"dec"=>Counter(MemoryCounter::Dec),_=>return None,
    };Some((op,wide))
}

// Compiler resource cap, NOT the guest scratch allocation size.
fn scratch_static_address(base:u32,offset:i16,bytes:u32)->Option<u32>{
    let start=i64::from(base)+i64::from(offset);
    (start>=0 && start+i64::from(bytes)<=4096 && bytes>0).then_some(start as u32)
}
fn scratch_transfer_shape(name:&str)->Option<(bool,u32,bool,Option<bool>)>{
    let (store,rest)=if let Some(r)=name.strip_prefix("scratch_load_"){(false,r)}else{(true,name.strip_prefix("scratch_store_")?)};
    if let Some(r)=rest.strip_prefix("dword"){return Some((store,4*u32::from(memory_word_count(r,true)?),false,None));}
    let half=rest.contains("_d16").then_some(rest.ends_with("_hi"));
    let (bits,signed)=if store{match rest{"byte"|"byte_d16_hi"=>(8,false),"short"|"short_d16_hi"=>(16,false),_=>return None}}else{global_subword(rest)?};
    Some((store,bits/8,signed,half))
}
fn smem_address_transfer(name:&str)->Option<(bool,u8)> {
    if let Some(rest)=name.strip_prefix("s_scratch_load_dword"){return memory_word_count(rest,false).filter(|&n|n<=4).map(|n|(false,n));}
    if let Some(rest)=name.strip_prefix("s_scratch_store_dword"){return memory_word_count(rest,false).filter(|&n|n<=4).map(|n|(true,n));}
    if let Some(rest)=name.strip_prefix("s_load_dword") {
        return memory_word_count(rest,false).map(|n|(false,n));
    }
    let n=memory_word_count(name.strip_prefix("s_store_dword")?,false)?;
    (n<=4).then_some((true,n))
}

// Scalar dword loads accept 1,2,4,8,16; vector global loads also accept x3.
fn memory_word_count(s:&str,vector:bool)->Option<u8> {
    Some(match s {
        ""=>1,"x2"=>2,"x3" if vector=>3,"x4"=>4,
        "x8" if !vector=>8,"x16" if !vector=>16,_=>return None,
    })
}
fn global_subword(rest:&str)->Option<(u32,bool)> {
    match rest {
        "ubyte"|"ubyte_d16"|"ubyte_d16_hi"=>Some((8,false)),
        "sbyte"|"sbyte_d16"|"sbyte_d16_hi"=>Some((8,true)),
        "ushort"|"short_d16"|"short_d16_hi"=>Some((16,false)),
        "sshort"=>Some((16,true)),
        _=>None,
    }
}
fn memory_last_start(n:u8)->u32 { (1<<16)-4*u32::from(n) }
fn smem_aligned_imm(offset:i32)->i32 { offset & !3 }

#[cfg(test)]
mod nte2_memory_tests {
    use super::*;
    #[test]
    fn wide_atomic_and_explicit_fp32_format_families() {
        for name in ["fcmpswap_x2","fmin_x2","fmax_x2"] { assert!(WideFloatAtomic::from_suffix(name).is_some()); }
        assert!(WideFloatAtomic::from_suffix("fmin").is_none());
        for name in ["inc_x2","dec_x2","cmpswap_x2","smin_x2"] { assert!(integer_memory_atomic(name).is_some_and(|(_,wide)|wide)); }
        let formats:Vec<_>=(1u8..=127).filter_map(buffer_format).filter(|(bits,n)|matches!(n,Numeric::Float)&&bits.iter().all(|&w|w==32)).map(|(bits,_)|bits.len()).collect();
        assert_eq!(formats,vec![1,2,3,4]);
    }

    #[test]
    fn shared_integer_atomic_family_and_widths() {
        for op in ["add","sub","and","or","xor","smin","smax","umin","umax","swap","cmpswap","inc","dec"] {
            assert!(matches!(integer_memory_atomic(op),Some((_,false))));
            assert!(matches!(integer_memory_atomic(&format!("{op}_x2")),Some((_,true))));
        }
        assert!(matches!(integer_memory_atomic("sub_x2"),Some((IntegerMemoryAtomic::Simple(0,true),true))));
        assert!(matches!(integer_memory_atomic("cmpswap_x2"),Some((IntegerMemoryAtomic::Compare,true))));
        assert!(integer_memory_atomic("fadd_x2").is_none());
        assert!(integer_memory_atomic("add_x4").is_none());
    }
    #[test]
    fn scalar_store_transfer_widths() {
        for (name,n) in [("s_store_dword",1),("s_store_dwordx2",2),("s_store_dwordx4",4)] {
            assert_eq!(smem_address_transfer(name),Some((true,n)));
        }
        for name in ["s_store_dwordx3","s_store_dwordx8","s_store_dwordx16","s_buffer_store_dword","s_scratch_store_dwordx8"] {
            assert_eq!(smem_address_transfer(name),None);
        }
        assert_eq!(smem_address_transfer("s_load_dwordx16"),Some((false,16)));
    }
    #[test]
    fn scratch_transfer_shapes_and_static_bounds() {
        assert_eq!(scratch_transfer_shape("scratch_load_sbyte_d16_hi"),Some((false,1,true,Some(true))));
        assert_eq!(scratch_transfer_shape("scratch_store_short_d16_hi"),Some((true,2,false,Some(true))));
        assert_eq!(scratch_transfer_shape("scratch_load_dwordx4"),Some((false,16,false,None)));
        assert_eq!(scratch_static_address(4,-4,4),Some(0));
        assert_eq!(scratch_static_address(0,-1,4),None);
        assert_eq!(scratch_static_address(4093,0,4),None);
        assert_eq!(scratch_static_address(u32::MAX,1,4),None);
        for n in ["","x2","x4"] {let width=memory_word_count(n,false).unwrap();assert_eq!(smem_address_transfer(&format!("s_scratch_load_dword{n}")),Some((false,width)));assert_eq!(smem_address_transfer(&format!("s_scratch_store_dword{n}")),Some((true,width)));}
    }
    #[test]
    fn scalar_destinations_and_counter_dispatch() {
        assert!(smem_destination_shape(0,16));
        assert!(smem_destination_shape(104,2));
        assert!(smem_destination_shape(106,2));
        assert!(!smem_destination_shape(105,2));
        assert!(!smem_destination_shape(104,4));
        assert!(!smem_destination_shape(124,1));
        assert!(smem_destination_shape(255,1));
        assert!(!smem_destination_shape(255,2));
        assert_eq!(MemoryCounter::from_suffix("inc"),Some(MemoryCounter::Inc));
        assert_eq!(MemoryCounter::from_suffix("dec"),Some(MemoryCounter::Dec));
        assert_eq!(MemoryCounter::from_suffix("inc_x2"),None);
        assert_eq!(MemoryCounter::from_suffix("csub"),Some(MemoryCounter::Csub));
        assert_eq!(MemoryCounter::from_suffix("csub_x2"),None);
        assert!(integer_memory_atomic("csub_x2").is_none());
    }
    #[test]
    fn page_batched_transfer_boundary() {
        for n in 1..=4u8 {
            for lo in 0..65536u32 {
                assert_eq!(lo<=memory_last_start(n),
                    u64::from(lo)+u64::from(n)*4<=65536);
            }
        }
        assert_eq!(memory_last_start(4),0xfff0);
        assert_eq!(memory_last_start(2),0xfff8);
    }
    #[test]
    fn smem_signed_immediate_alignment() {
        for imm in -(1i32<<20)..(1i32<<20) {
            assert_eq!(smem_aligned_imm(imm),imm.div_euclid(4)*4);
        }
    }
    #[test]
    fn global_subword_opcode_shapes() {
        for (name,bits,signed) in [("ubyte",8,false),("sbyte_d16_hi",8,true),("short_d16",16,false),("sshort",16,true)] {
            assert_eq!(global_subword(name),Some((bits,signed)));
        }
        assert_eq!(global_subword("dword"),None);
        assert_eq!(global_subword("short_d16_reserved"),None);
    }
    #[test]
    fn scalar_vector_widths() {
        for (s,n) in [("",1),("x2",2),("x4",4),("x8",8),("x16",16)] {
            assert_eq!(memory_word_count(s,false),Some(n));
        }
        assert_eq!(memory_word_count("x3",false),None);
        assert_eq!(memory_word_count("x3",true),Some(3));
        assert_eq!(memory_word_count("x8",true),None);
        assert_eq!(memory_word_count("x0",false),None);
    }
}
