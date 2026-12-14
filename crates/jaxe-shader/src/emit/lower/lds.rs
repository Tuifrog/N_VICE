impl<'a> Lower<'a> {
    /// LDS (thread-group shared memory) and `ds_swizzle`.
    fn ds(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Ds {
            dst,
            addr,
            data,
            offset0,
            offset1,
            gds,
        } = &inst.fields
        else {
            unreachable!()
        };
        let name = inst.name();
        if name == "ds_nop" { return Ok(()); }
        if *gds { return Err("GDS"); }
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let offset = u32::from(*offset0) | u32::from(*offset1) << 8;
        let dst_reg = match dst {
            Some(Operand::Vector { reg, .. }) => Some(*reg),
            _ => None,
        };
        if name == "ds_swizzle_b32" {
            // Bit 15 set: each lane of a quad picks a lane of it; else lanes
            // of each group of 32 combine their index with and/or/xor masks.
            let quad = quad_swizzle(offset);
            // Mesh: host quads are threads 4n..4n+3 of a 1D group, as the
            // console's, so quad-local swizzles read through quad operations.
            let mesh_quad = self.s.mesh.is_some() && quad;
            if !mesh_quad {
                self.cross_lane(quad)?;
            }
            // The source sits in the address field.
            let x = self.vgprs(inst, addr.as_ref().ok_or("a swizzle source")?, 1)?[0];
            // A source lane outside EXEC gives 0. The guard is each lane's own EXEC bit, so
            // this is right where every lane of the wave is at this instruction; a lane that
            // left through a branch is read as the host gives it, as before.
            let x = match guard {
                Some(g) if self.rules.swizzle_exec => {
                    let z = self.s.m.i32(0);
                    self.s.m.select(c, g, x, z)
                }
                _ => x,
            };
            if self.s.pixel && quad {
                // the quad position each position reads: the 2-bit selectors, or the
                // and/or/xor masks on the two low bits (the others keep the quad)
                let pick: [u32; 4] = std::array::from_fn(|p| {
                    let p = p as u32;
                    if offset & 0x8000 != 0 {
                        offset >> (2 * p) & 3
                    } else {
                        let (and, or, xor) = (offset & 3, offset >> 5 & 3, offset >> 10 & 3);
                        ((p & and) | or) ^ xor
                    }
                });
                let r = self.quad_read(x, pick);
                let reg = dst_reg.ok_or("a swizzle result")?;
                self.write(inst, Reg::V(reg), r, guard);
                return Ok(());
            }
            let lane = self.lane_index();
            let k = |l: &mut Self, v: u32| l.s.m.i32(v);
            let src = if offset & 0x8000 != 0 {
                let (three, one) = (k(self, 3), k(self, 1));
                let sel = self.s.m.bin(c, Bin::And, lane, three);
                let sh = self.s.m.bin(c, Bin::Shl, sel, one);
                let pattern = k(self, offset & 0xFF);
                let pick = self.s.m.bin(c, Bin::LShr, pattern, sh);
                let pick = self.s.m.bin(c, Bin::And, pick, three);
                let not3 = k(self, !3);
                let base = self.s.m.bin(c, Bin::And, lane, not3);
                self.s.m.bin(c, Bin::Or, base, pick)
            } else {
                let and = k(self, offset & 0x1F | !0x1F);
                let or = k(self, offset >> 5 & 0x1F);
                let xor = k(self, offset >> 10 & 0x1F);
                let t = self.s.m.bin(c, Bin::And, lane, and);
                let t = self.s.m.bin(c, Bin::Or, t, or);
                self.s.m.bin(c, Bin::Xor, t, xor)
            };
            let r = if mesh_quad {
                self.quad_pick(x, src)
            } else {
                self.read_lane(x, src)
            };
            let reg = dst_reg.ok_or("a swizzle result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        if name=="ds_permute_b32" {
            if self.s.wave_size!=Some(self.wave()) || !self.left.is_empty() || self.halves.is_some(){return Err("forward permute requires native waves without stripped branches");}
            self.cross_lane(false)?;
            let reg=dst_reg.ok_or("forward permute destination")?;
            let a=self.vgprs(inst,addr.as_ref().ok_or("forward permute address")?,1)?[0];
            let x=self.vgprs(inst,data.first().ok_or("forward permute data")?,1)?[0];
            let off=self.s.m.i32(offset);let two=self.s.m.i32(2);let mask=self.s.m.i32(31);let zero=self.s.m.i32(0);
            let a=self.s.m.bin(c,Bin::Add,a,off);let a=self.s.m.bin(c,Bin::LShr,a,two);let dest=self.s.m.bin(c,Bin::And,a,mask);
            let me=self.lane_index();let k32=self.s.m.i32(32);let half=self.s.m.bin(c,Bin::And,me,k32);let local=self.s.m.bin(c,Bin::And,me,mask);
            let active=guard.unwrap_or_else(||self.s.m.bool(true));let four=self.s.m.named_struct("dx.types.fouri32",vec![self.s.t.i32;4]);
            let ballot=self.s.op(c,"waveActiveBallot",Attr::NoUnwind,four,116,&[active]);let lo=self.s.m.extract(c,ballot,0);let hi=self.s.m.extract(c,ballot,1);
            let is_lo=self.s.m.cmp(c,pred::EQ,half,zero);let bits=self.s.m.select(c,is_lo,lo,hi);
            let mut result=zero;
            for k in 0..32u32 {
                let bit=self.s.m.i32(1<<k);let present=self.s.m.bin(c,Bin::And,bits,bit);let present=self.s.m.cmp(c,pred::NE,present,zero);
                let k=self.s.m.i32(k);let lane=self.s.m.bin(c,Bin::Or,half,k);let lane=self.s.m.select(c,present,lane,me);
                let target=self.read_lane(dest,lane);let value=self.read_lane(x,lane);
                let hit=self.s.m.cmp(c,pred::EQ,target,local);let hit=self.s.m.bin(c,Bin::And,present,hit);result=self.s.m.select(c,hit,value,result);
            }
            self.write(inst,Reg::V(reg),result,guard);return Ok(());
        }
        if name == "ds_bpermute_b32" {
            // Backward permute: no LDS is touched. Each lane takes the data
            // register of the lane its address names, (address + offset) / 4
            // within its 32-lane half (a wave of 64 permutes as two waves of
            // 32: lane (own lane & 32) | (index & 31)); a source lane outside
            // EXEC gives 0. (the title's checkerboard shadow-mask generators
            // read their neighbours' samples with it; without them every
            // shadowed light was multiplied by an empty mask.)
            // shortcut: a source lane that is not at this instruction on the
            // host (it left through a branch, not a guard) is read as the
            // host gives it; the console reads 0.
            self.cross_lane(false)?;
            let at = self.vgprs(inst, addr.as_ref().ok_or("a permute address")?, 1)?[0];
            let x = self.vgprs(inst, data.first().ok_or("a permute source")?, 1)?[0];
            let o = self.s.m.i32(offset);
            let at = self.s.m.bin(c, Bin::Add, at, o);
            let two = self.s.m.i32(2);
            let src = self.s.m.bin(c, Bin::LShr, at, two);
            let k31 = self.s.m.i32(31);
            let mut src = self.s.m.bin(c, Bin::And, src, k31);
            if self.wave() == 64 {
                // the half this lane is in: on host waves of 64 lanes the host lane's bit 5;
                // on host waves of 32 each host wave is one half, whose lanes are 0..31
                let lane = self.lane_index();
                let k32 = self.s.m.i32(32);
                let half = self.s.m.bin(c, Bin::And, lane, k32);
                src = self.s.m.bin(c, Bin::Or, src, half);
            }
            let x = match guard {
                Some(g) => {
                    let z = self.s.m.i32(0);
                    self.s.m.select(c, g, x, z)
                }
                None => x,
            };
            let r = self.read_lane(x, src);
            let reg = dst_reg.ok_or("a permute result")?;
            self.write(inst, Reg::V(reg), r, guard);
            return Ok(());
        }
        let guest_words=match &self.x.native.io {
            StageIo::Cs(cs)=> {
                let n=cs.lds_bytes()/4;
                super::by_hash::current_lowering().own_barriers.map_or(n,|own|n.min(own))
            }
            StageIo::Ms(ms)=>ms.lds_bytes.div_ceil(4),
            _=>0,
        }.min(self.s.lds_dwords);
        if guest_words==0 {
            return Err("LDS the program does not allocate");
        }
        if matches!(name,"ds_append"|"ds_consume") {
            // One update per native wave, with pre-update value broadcast to EXEC.
            if self.wide_lds_program || self.s.wave_size!=Some(self.wave()) || !self.left.is_empty() || self.halves.is_some(){return Err("LDS counter requires native waves and 32-bit LDS");}
            self.cross_lane(false)?;
            let reg=dst_reg.ok_or("LDS counter destination")?;
            let m0=self.i32_of(inst.read(Reg::S(crate::ir::M0)).ok_or("LDS counter M0")?)?;
            let c=self.cur;let zero=self.s.m.i32(0);let mask=self.s.m.i32(0xffff);let off=self.s.m.i32(offset);
            let base=self.s.m.bin(c,Bin::And,m0,mask);let byte=self.s.m.bin(c,Bin::Add,base,off);
            let max=self.s.m.i32(lds_last_start(guest_words,4));let fits=self.s.m.cmp(c,pred::IULE,byte,max);
            let three=self.s.m.i32(3);let low=self.s.m.bin(c,Bin::And,byte,three);let aligned=self.s.m.cmp(c,pred::EQ,low,zero);let valid=self.s.m.bin(c,Bin::And,fits,aligned);
            let active=guard.unwrap_or_else(||self.s.m.bool(true));let four=self.s.m.named_struct("dx.types.fouri32",vec![self.s.t.i32;4]);
            let ballot=self.s.op(c,"waveActiveBallot",Attr::NoUnwind,four,116,&[active]);let lo=self.s.m.extract(c,ballot,0);let hi=self.s.m.extract(c,ballot,1);
            let count_lo=self.s.op(c,"unaryBits.i32",Attr::ReadNone,self.s.t.i32,31,&[lo]);let count_hi=self.s.op(c,"unaryBits.i32",Attr::ReadNone,self.s.t.i32,31,&[hi]);let count=self.s.m.bin(c,Bin::Add,count_lo,count_hi);
            let any=self.s.m.cmp(c,pred::NE,count,zero);let lo_nonzero=self.s.m.cmp(c,pred::NE,lo,zero);
            let flo=self.s.op(c,"unaryBits.i32",Attr::ReadNone,self.s.t.i32,32,&[lo]);let fhi=self.s.op(c,"unaryBits.i32",Attr::ReadNone,self.s.t.i32,32,&[hi]);let k32=self.s.m.i32(32);let fhi=self.s.m.bin(c,Bin::Add,fhi,k32);
            let leader=self.s.m.select(c,lo_nonzero,flo,fhi);let me=self.lane_index();let leader=self.s.m.select(c,any,leader,me);let first=self.s.m.cmp(c,pred::EQ,me,leader);let first=self.s.m.bin(c,Bin::And,first,any);let first=self.s.m.bin(c,Bin::And,first,valid);
            let sh=self.s.m.i32(2);let index=self.s.m.bin(c,Bin::LShr,byte,sh);let safe=self.s.m.select(c,first,index,zero);let lds=self.s.lds();let ptr=self.s.m.element(c,lds,safe);
            let at=self.begin_guarded(Some(first));let old=self.s.m.atomic(self.cur,if name=="ds_append"{Rmw::Add}else{Rmw::Sub},ptr,count);let old=self.end_guarded(at,&[(old,zero)])[0];
            let old=self.read_lane(old,leader);self.write(inst,Reg::V(reg),old,guard);return Ok(());
        }
        let a=if matches!(name,"ds_read_addtid_b32"|"ds_write_addtid_b32") {
            if self.s.wave_size!=Some(if self.x.native.wave64{64}else{32}){return Err("LDS addtid requires native wave size");}
            self.cross_lane(false)?;
            let m0=self.i32_of(inst.read(Reg::S(crate::ir::M0)).ok_or("LDS addtid M0")?)?;
            let mask=self.s.m.i32(0xffff);let base=self.s.m.bin(self.cur,Bin::And,m0,mask);
            let lane=self.lane_index();let sh=self.s.m.i32(2);let step=self.s.m.bin(self.cur,Bin::Shl,lane,sh);
            self.s.m.bin(self.cur,Bin::Add,base,step)
        }else{self.vgprs(inst,addr.as_ref().ok_or("an LDS address")?,1)?[0]};
        let wide_program=self.wide_lds_program;
        if name=="ds_condxchg32_rtn_b64" {
            // Legacy catalogue compatibility: two independently conditional
            // exchanges, not an indivisible 64-bit transaction.
            if wide_program || guest_words<2 {return Err("conditional dword exchange requires 32-bit LDS");}
            let reg=dst_reg.ok_or("conditional dword exchange destination")?;
            if reg==255 || inst.write(Reg::V(reg)).is_none() || inst.write(Reg::V(reg+1)).is_none(){return Err("conditional dword exchange result range");}
            let vals=self.vgprs(inst,data.first().ok_or("conditional dword exchange data")?,2)?;
            let c=self.cur;let off=self.s.m.i32(offset);let at=self.s.m.bin(c,Bin::Add,a,off);let mask=self.s.m.i32(0xfff8);let byte=self.s.m.bin(c,Bin::And,at,mask);
            let max=self.s.m.i32(lds_last_start(guest_words,8));let valid=self.s.m.cmp(c,pred::IULE,byte,max);let valid=match guard{Some(g)=>self.s.m.bin(c,Bin::And,g,valid),None=>valid};
            let zero=self.s.m.i32(0);let sh=self.s.m.i32(2);let index=self.s.m.bin(c,Bin::LShr,byte,sh);let index=self.s.m.select(c,valid,index,zero);let lds=self.s.lds();
            let outer=self.begin_guarded(Some(valid));let mut results=Vec::new();
            for (k,&word) in vals.iter().enumerate(){
                let c=self.cur;let k=self.s.m.i32(k as u32);let index=self.s.m.bin(c,Bin::Add,index,k);let ptr=self.s.m.element(c,lds,index);
                let high=self.s.m.i32(0x80000000);let flag=self.s.m.bin(c,Bin::And,word,high);let flag=self.s.m.cmp(c,pred::NE,flag,zero);let mask=self.s.m.i32(0x7fffffff);let value=self.s.m.bin(c,Bin::And,word,mask);
                // Atomic OR of zero for the read-only case; exchange if flagged.
                let pre=self.cur;let yes=self.s.m.new_block();let no=self.s.m.new_block();let join=self.s.m.new_block();self.s.m.terminate(pre,Term::CondBr(flag,yes,no));
                let old_yes=self.s.m.atomic(yes,Rmw::Xchg,ptr,value);self.s.m.terminate(yes,Term::Br(join));let old_no=self.s.m.atomic(no,Rmw::Or,ptr,zero);self.s.m.terminate(no,Term::Br(join));self.cur=join;
                let result=self.s.m.phi(join,self.s.t.i32);self.s.m.set_phi(result,vec![(old_yes,yes),(old_no,no)]);results.push((result,zero));
            }
            let results=self.end_guarded(outer,&results);for (k,v) in results.into_iter().enumerate(){self.write(inst,Reg::V(reg+k as u8),v,guard);}return Ok(());
        }
        if let Some(op)=lds_wide_op(name).or_else(||if wide_program {lds_wide_transfer(name)}else{None}) {
            return self.ds_wide(inst,a,offset,guest_words,guard,op);
        }
        // Use only guest LDS words, never the translator's exchange/counter
        // scratch. A wrapped or out-of-range byte address cannot reach a
        // host pointer outside the group allocation. All memory operations
        // run only in bounds, and skipped reads return zero.
        let dword=|l:&mut Self,bytes:u32,access_bytes:u32|->(V,V) {
            let c=l.cur;
            let off=l.s.m.i32(bytes);
            let at=l.s.m.bin(c,Bin::Add,a,off);
            let limit=l.s.m.i32(lds_last_start(guest_words,access_bytes));
            let within=l.s.m.cmp(c,pred::IULE,at,limit);
            let no_wrap=l.s.m.cmp(c,pred::IUGE,at,a);
            let valid=l.s.m.bin(c,Bin::And,within,no_wrap);
            let two=l.s.m.i32(2);
            let index=l.s.m.bin(c,Bin::LShr,at,two);
            let zero=l.s.m.i32(0);
            let active=match guard {
                Some(g)=>l.s.m.bin(c,Bin::And,g,valid),
                None=>valid,
            };
            let safe=l.s.m.select(c,active,index,zero);
            let lds=l.s.lds();
            (l.s.m.element(c,lds,safe),active)
        };
        if matches!(name,"ds_read_addtid_b32"|"ds_write_addtid_b32") {
            let (ptr,valid)=dword(self,offset,4);
            let off=self.s.m.i32(offset);let byte=self.s.m.bin(self.cur,Bin::Add,a,off);
            let three=self.s.m.i32(3);let low=self.s.m.bin(self.cur,Bin::And,byte,three);let zero=self.s.m.i32(0);
            let aligned=self.s.m.cmp(self.cur,pred::EQ,low,zero);let valid=self.s.m.bin(self.cur,Bin::And,valid,aligned);
            if name=="ds_read_addtid_b32" {let reg=dst_reg.ok_or("LDS addtid result")?;let x=self.lds_checked_load(ptr,valid);self.write(inst,Reg::V(reg),x,guard);}
            else {let x=self.vgprs(inst,data.first().ok_or("LDS addtid data")?,1)?[0];let at=self.begin_guarded(Some(valid));self.s.m.store(self.cur,ptr,x);self.end_guarded(at,&[]);}
            return Ok(());
        }
        if let Some(op)=lds_src2_integer(name) {
            // Immediate form only. Register-derived offsets and aliasing A=B
            // need a separately validated memory-to-memory transaction.
            let delta=lds_src2_delta(offset).ok_or("LDS src2 dynamic or aliasing offset")?;
            if matches!(&op,LdsSrc2::FloatAdd) && (self.float_mode.field(0,2)!=Some(0) || self.float_mode.field(4,2)!=Some(0)) {return Err("LDS src2 FP32 add requires default rounding/flush");}
            if matches!(&op,LdsSrc2::FloatMinMax(_)) && self.float_mode.field(4,2)!=Some(3) {return Err("LDS src2 FP32 minmax requires preserved denormals");}
            let (dest,valid)=dword(self,0,4);
            let positive=delta>=0;
            let delta=self.s.m.i32(delta as u32);let c=self.cur;
            let source=self.s.m.bin(c,Bin::Add,a,delta);
            let max=self.s.m.i32(lds_last_start(guest_words,4));let fits=self.s.m.cmp(c,pred::IULE,source,max);
            let nowrap=self.s.m.cmp(c,if positive{pred::IUGE}else{pred::IULE},source,a);
            let fits=self.s.m.bin(c,Bin::And,fits,nowrap);
            let three=self.s.m.i32(3);let low=self.s.m.bin(c,Bin::And,a,three);let zero=self.s.m.i32(0);
            let aligned=self.s.m.cmp(c,pred::EQ,low,zero);let valid=self.s.m.bin(c,Bin::And,valid,fits);let valid=self.s.m.bin(c,Bin::And,valid,aligned);
            let two=self.s.m.i32(2);let index=self.s.m.bin(c,Bin::LShr,source,two);
            let safe=self.s.m.select(c,valid,index,zero);let lds=self.s.lds();let ptr=self.s.m.element(c,lds,safe);
            let at=self.begin_guarded(Some(valid));
            // Snapshot the second dword atomically, then atomically update A.
            // This does not claim a two-address atomic transaction.
            let val=self.s.m.atomic(self.cur,Rmw::Or,ptr,zero);
            match op {
                LdsSrc2::Native(rmw)=>{self.s.m.atomic(self.cur,rmw,dest,val);}
                LdsSrc2::Update(update)=>{self.lds_integer_update(dest,val,update);}
                LdsSrc2::FloatAdd=>{self.lds_float_add(dest,val);}
                LdsSrc2::FloatMinMax(max)=>{self.lds_float_min_max(dest,val,max);}
            }
            self.end_guarded(at,&[]);return Ok(());
        }
        let width = |n: &str| match n.rsplit('_').next() {
            Some("b64") => 2,
            Some("b96") => 3,
            Some("b128") => 4,
            _ => 1,
        };
        // (byte offset, dwords) per element; read2/write2 scale their two
        // offsets by the element size (×64 for st64).
        let pair = |n: &str| -> Vec<(u32, u32)> {
            let w = width(n);
            lds_pair_offsets(*offset0,*offset1,w,n.contains("st64")).to_vec()
        };
        // Bytes and halves: the dword holding them, and their bit position
        // in it (naturally aligned, so they never straddle dwords).
        // `_d16` reads fill a register's low half (`_d16_hi` its high half)
        // and keep the other; `_d16_hi` writes take the data's high half.
        let base = name.trim_end_matches("_hi").trim_end_matches("_d16");
        let sub = match base {
            "ds_read_u8" | "ds_read_i8" | "ds_write_b8" => Some(8u32),
            "ds_read_u16" | "ds_read_i16" | "ds_write_b16" => Some(16),
            _ => None,
        };
        let sub = sub.filter(|_| {
            base == name
                || name.ends_with("_d16") && base.starts_with("ds_read")
                || name.ends_with("_d16_hi")
        });
        if let Some(bits) = sub {
            let (p,valid)=dword(self,offset,bits/8);
            let o = self.s.m.i32(offset);
            let at = self.s.m.bin(c, Bin::Add, a, o);
            let three = self.s.m.i32(3);
            let byte = self.s.m.bin(c, Bin::And, at, three);
            let sh = self.s.m.bin(c, Bin::Shl, byte, three);
            let mask = self.s.m.i32((1u32 << bits) - 1);
            if name.starts_with("ds_read") {
                let reg = dst_reg.ok_or("an LDS read result")?;
                let w=self.lds_checked_load(p,valid);
                let c=self.cur;
                let x = self.s.m.bin(c, Bin::LShr, w, sh);
                let x = if base.contains("_i") {
                    let k = self.s.m.i32(32 - bits);
                    let x = self.s.m.bin(c, Bin::Shl, x, k);
                    self.s.m.bin(c, Bin::AShr, x, k)
                } else {
                    self.s.m.bin(c, Bin::And, x, mask)
                };
                let x = if base == name {
                    x
                } else {
                    let old = match inst.read(Reg::V(reg)) {
                        Some(v) => self.i32_of(v)?,
                        None => self.s.m.i32(0),
                    };
                    let half = self.s.m.i32(0xFFFF);
                    let x = self.s.m.bin(c, Bin::And, x, half);
                    let (x, keep) = if name.ends_with("_hi") {
                        let k16 = self.s.m.i32(16);
                        (self.s.m.bin(c, Bin::Shl, x, k16), half)
                    } else {
                        (x, self.s.m.i32(0xFFFF_0000))
                    };
                    let old = self.s.m.bin(c, Bin::And, old, keep);
                    self.s.m.bin(c, Bin::Or, old, x)
                };
                self.write(inst, Reg::V(reg), x, guard);
            } else {
                // Publish the masked word with one successful CAS, not
                // separate clear and set atomics visible to another lane.
                let mut x = self.vgprs(inst, data.first().ok_or("an LDS write")?, 1)?[0];
                if name != base {
                    // The data's high half.
                    let k16 = self.s.m.i32(16);
                    x = self.s.m.bin(c, Bin::LShr, x, k16);
                }
                let x = self.s.m.bin(c, Bin::And, x, mask);
                let x = self.s.m.bin(c, Bin::Shl, x, sh);
                let m = self.s.m.bin(c, Bin::Shl, mask, sh);
                let at = self.begin_guarded(Some(valid));
                self.lds_integer_update(p,m,LdsUpdate::MaskOr(x));
                self.end_guarded(at, &[]);
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("ds_read") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return Err("an LDS read of bytes or halves");
            };
            let reg = dst_reg.ok_or("an LDS read result")?;
            let mut n = 0;
            for (off, w) in elements {
                for k in 0..w {
                    let (p,valid)=dword(self,off+4*k,4);
                    let x=self.lds_checked_load(p,valid);
                    self.write(inst, Reg::V(reg + n), x, guard);
                    n += 1;
                }
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("ds_write") {
            let elements = if rest.starts_with('2') {
                pair(name)
            } else if matches!(rest, "_b32" | "_b64" | "_b96" | "_b128") {
                vec![(offset, width(name))]
            } else {
                return Err("an LDS write of bytes or halves");
            };
            if let Some((first, constants)) = self.first_thread_init(b, i, addr.as_ref(), data, &elements)
                .filter(|(_,xs)|xs.iter().all(|&(bytes,_)|bytes/4<guest_words)) {
                let at = self.begin_guarded(Some(first));
                for (bytes, x) in constants {
                    let (index, x) = (self.s.m.i32(bytes / 4), self.s.m.i32(x));
                    let lds = self.s.lds();
                    let ptr = self.s.m.element(self.cur, lds, index);
                    self.s.m.store(self.cur, ptr, x);
                }
                self.end_guarded(at, &[]);
                return Ok(());
            }
            let mut stores = Vec::new();
            for (e, (off, w)) in elements.into_iter().enumerate() {
                let vals = self.vgprs(inst, data.get(e).ok_or("an LDS write")?, w as u8)?;
                for (k, x) in vals.into_iter().enumerate() {
                    stores.push((off + 4 * k as u32, x));
                }
            }
            for (off,x) in stores {
                let (p,valid)=dword(self,off,4);
                let at=self.begin_guarded(Some(valid));
                self.s.m.store(self.cur,p,x);
                self.end_guarded(at,&[]);
            }
            return Ok(());
        }
        // Two independent dword exchanges. Resolve all operands before
        // issuing either side effect, then publish both returned words.
        if matches!(name,"ds_wrxchg2_rtn_b32"|"ds_wrxchg2st64_rtn_b32") {
            let reg=dst_reg.ok_or("LDS pair exchange destination")?;
            let hi=reg.checked_add(1).ok_or("LDS pair exchange destination overflow")?;
            if inst.write(Reg::V(reg)).is_none() || inst.write(Reg::V(hi)).is_none() {
                return Err("LDS pair exchange SSA destinations");
            }
            let a=self.vgprs(inst,data.first().ok_or("LDS pair exchange data0")?,1)?[0];
            let b=self.vgprs(inst,data.get(1).ok_or("LDS pair exchange data1")?,1)?[0];
            let zero=self.s.m.i32(0);
            let mut result=Vec::with_capacity(2);
            for ((off,_),value) in pair(name).into_iter().zip([a,b]) {
                let (p,valid)=dword(self,off,4);
                let at=self.begin_guarded(Some(valid));
                let old=self.s.m.atomic(self.cur,Rmw::Xchg,p,value);
                result.push(self.end_guarded(at,&[(old,zero)])[0]);
            }
            self.write(inst,Reg::V(reg),result[0],guard);
            self.write(inst,Reg::V(hi),result[1],guard);
            return Ok(());
        }
        // Atomics: the old value returns with `_rtn`.
        let op = name
            .strip_prefix("ds_")
            .map(|n| n.replace("_rtn", ""))
            .ok_or("an LDS operation")?;
        use super::bitcode::Rmw;
        let rmw = match op.as_str() {
            "add_u32" => Some(Rmw::Add),
            "sub_u32" => Some(Rmw::Sub),
            "and_b32" => Some(Rmw::And),
            "or_b32" => Some(Rmw::Or),
            "xor_b32" => Some(Rmw::Xor),
            "min_i32" => Some(Rmw::Min),
            "max_i32" => Some(Rmw::Max),
            "min_u32" => Some(Rmw::UMin),
            "max_u32" => Some(Rmw::UMax),
            "wrxchg_b32" => Some(Rmw::Xchg),
            "add_f32" | "cmpst_b32" | "cmpst_f32" | "max_f32" | "min_f32" | "rsub_u32" | "inc_u32" | "dec_u32" | "mskor_b32" | "wrap_b32" => None,
            _ => return Err("an LDS operation"),
        };
        let v0 = self.vgprs(inst, data.first().ok_or("an LDS atomic")?, 1)?[0];
        let v1 = match data.get(1) {
            Some(d) => Some(self.vgprs(inst, d, 1)?[0]),
            None => None,
        };
        let old_reg = dst_reg.and_then(|r| inst.read(Reg::V(r)).map(|v| (r, v)));
        let outside = match old_reg {
            Some((_, v)) => self.i32_of(v).unwrap_or(self.s.m.i32(0)),
            None => self.s.m.i32(0),
        };
        let flush=if op=="cmpst_f32" {Some(self.atomic_compare_flush()?)}else{None};
        if op=="add_f32" && (self.float_mode.field(0,2)!=Some(0) || self.float_mode.field(4,2)!=Some(0)){return Err("LDS FP32 add needs default rounding/flush");}
        let (p,mut valid)=dword(self,offset,4);
        if flush.is_some() || matches!(op.as_str(),"add_f32"|"wrap_b32") {
            let c=self.cur;
            let off=self.s.m.i32(offset);
            let byte=self.s.m.bin(c,Bin::Add,a,off);
            let three=self.s.m.i32(3);
            let low=self.s.m.bin(c,Bin::And,byte,three);
            let zero=self.s.m.i32(0);
            let aligned=self.s.m.cmp(c,pred::EQ,low,zero);
            valid=self.s.m.bin(c,Bin::And,valid,aligned);
        }
        // Inactive lanes retain the destination. Active OOB atomics return
        // zero without touching either guest LDS or internal scratch.
        let zero=self.s.m.i32(0);
        let outside=match guard {
            Some(g)=>self.s.m.select(self.cur,g,zero,outside),
            None=>zero,
        };
        if let Some(max) = match op.as_str() {
            "max_f32" => Some(true),
            "min_f32" => Some(false),
            _ => None,
        } {
            let at = self.begin_guarded(Some(valid));
            let r = self.lds_float_min_max(p, v0, max);
            let r = self.end_guarded(at, &[(r, outside)])[0];
            if let Some(reg) = dst_reg {
                self.write(inst, Reg::V(reg), r, None);
            }
            return Ok(());
        }
        let update=match op.as_str() {
            "rsub_u32"=>Some(LdsUpdate::ReverseSub), "inc_u32"=>Some(LdsUpdate::Inc),
            "dec_u32"=>Some(LdsUpdate::Dec), "mskor_b32"=>Some(LdsUpdate::MaskOr(v1.ok_or("an LDS mask value")?)),
            "wrap_b32"=>Some(LdsUpdate::Wrap(v1.ok_or("an LDS wrap addend")?)),
            _=>None,
        };
        if matches!(op.as_str(),"cmpst_b32"|"cmpst_f32") && v1.is_none() {return Err("an LDS compare");}
        let at = self.begin_guarded(Some(valid));
        let r = match rmw {
            Some(Rmw::Add) if super::by_hash::current_lowering().exchanged_adds => self.lds_exchanged_add(p, v0),
            Some(op) => self.s.m.atomic(self.cur, op, p, v0),
            None if op=="add_f32"=>self.lds_float_add(p,v0),
            None if update.is_some()=>self.lds_integer_update(p,v0,update.unwrap()),
            None if flush.is_some()=>self.lds_atomic_float_compare(p,v0,v1.expect("LDS compare data"),flush.unwrap()),
            // Compare with data0, store data1.
            None => self
                .s
                .m
                .cmpxchg(self.cur, p, v0, v1.ok_or("an LDS compare")?),
        };
        let r = self.end_guarded(at, &[(r, outside)])[0];
        if let Some(reg) = dst_reg {
            self.write(inst, Reg::V(reg), r, None);
        }
        Ok(())
    }

    // Native i64 TGSM, restricted to programs whose guest allocation is
    // not shared with 32-bit guest accesses or translator rendezvous data.
    fn ds_wide(&mut self,inst:&Inst,a:V,offset:u32,guest_words:u32,guard:Option<V>,op:LdsWide)->Result<(),Why> {
        use super::bitcode::Rmw;
        if self.s.threads.is_none() || self.s.mesh.is_some() || guest_words<2 || guest_words%2!=0 || self.s.lds_dwords!=guest_words {return Err("wide LDS requires exclusive compute storage");}
        let Fields::Ds{dst,data,offset0,offset1,..}=&inst.fields else{unreachable!()};
        let pair=matches!(op,LdsWide::Pair|LdsWide::Load(true)|LdsWide::Store(true));
        let load=matches!(op,LdsWide::Load(_));let store=matches!(op,LdsWide::Store(_));
        let binary=matches!(op,LdsWide::Compare|LdsWide::MaskOr|LdsWide::Float(WideFloatAtomic::Compare));
        let float_mode=match op {LdsWide::Float(kind)|LdsWide::Src2Float(kind)=>Some(self.wide_float_atomic_mode(kind)?),_=>None};
        let src2_delta=if matches!(op,LdsWide::Src2(_)|LdsWide::Src2Float(_)) {
            if dst.is_some() || !data.is_empty(){return Err("wide LDS src2 operands");}
            let delta=lds_src2_delta(offset).ok_or("wide LDS src2 dynamic or aliasing offset")?;
            if delta%8!=0{return Err("wide LDS src2 requires aligned offset");}
            Some(delta)
        }else{None};
        let n=if pair{4}else{2};
        let reg=match dst {Some(Operand::Vector{reg,..})=>{
            if reg.checked_add(n-1).is_none() || (0..n).any(|k|inst.write(Reg::V(*reg+k)).is_none()){return Err("wide LDS SSA destination");}Some(*reg)
        },None=>None,_=>return Err("wide LDS destination")};
        let mut vals=Vec::new();
        if !load && src2_delta.is_none() {let need=if pair||binary{2}else{1};for d in data.iter().take(need) {let words=self.vgprs(inst,d,2)?;vals.push(self.join64(words[0],words[1]));}
            if vals.len()!=need{return Err("wide LDS data");}}
        let ty=self.s.m.int(64);let zero64=self.s.m.int_const(ty,0);
        let g=self.s.lds_wide();self.s.flags|=flags::INT64|flags::ATOMIC_SHARED64;
        let ptr=|l:&mut Self,off:i32|->(V,V){
            let c=l.cur;let off_v=l.s.m.i32(off as u32);let byte=l.s.m.bin(c,Bin::Add,a,off_v);
            let bound=l.s.m.i32(guest_words*4-8);let fits=l.s.m.cmp(c,pred::IULE,byte,bound);
            let nowrap=l.s.m.cmp(c,if off>=0{pred::IUGE}else{pred::IULE},byte,a);
            let mask=l.s.m.i32(7);let z=l.s.m.i32(0);let low=l.s.m.bin(c,Bin::And,byte,mask);let aligned=l.s.m.cmp(c,pred::EQ,low,z);
            let valid=l.s.m.bin(c,Bin::And,fits,nowrap);let valid=l.s.m.bin(c,Bin::And,valid,aligned);
            let valid=match guard{Some(g)=>l.s.m.bin(c,Bin::And,valid,g),None=>valid};
            let sh=l.s.m.i32(3);let index=l.s.m.bin(c,Bin::LShr,byte,sh);let index=l.s.m.select(c,valid,index,z);
            (l.s.m.element(c,g,index),valid)
        };
        if let Some(delta)=src2_delta {
            let (dest,dvalid)=ptr(self,0);let (source,svalid)=ptr(self,delta);
            let valid=self.s.m.bin(self.cur,Bin::And,dvalid,svalid);
            let at=self.begin_guarded(Some(valid));
            // Distinct aligned words. Atomic source snapshot and destination
            // update, not an indivisible transaction across both addresses.
            let val=self.s.m.atomic(self.cur,Rmw::Or,source,zero64);
            match op {
                LdsWide::Src2(update)=>{self.lds_wide_update(dest,val,None,update);}
                LdsWide::Src2Float(kind)=>{self.lds_wide_float(dest,val,None,kind,float_mode.expect("src2 mode"));}
                _=>unreachable!(),
            }
            self.end_guarded(at,&[]);return Ok(());
        }
        let mut results=Vec::new();
        if load || store {
            let elements=if pair{lds_pair_offsets(*offset0,*offset1,2,inst.name().contains("st64")).to_vec()}else{vec![(offset,2)]};
            for (i,(off,_)) in elements.into_iter().enumerate(){let (p,valid)=ptr(self,off as i32);let at=self.begin_guarded(Some(valid));
                if load {let old=self.s.m.atomic(self.cur,Rmw::Or,p,zero64);results.push(self.end_guarded(at,&[(old,zero64)])[0]);}
                else {self.s.m.atomic(self.cur,Rmw::Xchg,p,vals[i]);self.end_guarded(at,&[]);}}
        }else if pair {
            for ((off,_),value) in lds_pair_offsets(*offset0,*offset1,2,inst.name().contains("st64")).into_iter().zip(vals) {
                let (p,valid)=ptr(self,off as i32);let at=self.begin_guarded(Some(valid));let old=self.s.m.atomic(self.cur,Rmw::Xchg,p,value);
                results.push(self.end_guarded(at,&[(old,zero64)])[0]);
            }
        }else {
            let (p,valid)=ptr(self,offset as i32);let at=self.begin_guarded(Some(valid));
            let old=match op {
                LdsWide::Compare=>self.s.m.cmpxchg(self.cur,p,vals[0],vals[1]),
                LdsWide::MaskOr=>self.lds_wide_update(p,vals[0],Some(vals[1]),LdsWideUpdate::MaskOr),
                LdsWide::Update(u)=>self.lds_wide_update(p,vals[0],None,u),
                LdsWide::Float(kind)=>{
                    let compare=matches!(kind,WideFloatAtomic::Compare);
                    let (value,cmp)=if compare{(vals[1],Some(vals[0]))}else{(vals[0],None)};
                    self.lds_wide_float(p,value,cmp,kind,float_mode.expect("wide float mode"))
                }
                _=>unreachable!(),
            };
            results.push(self.end_guarded(at,&[(old,zero64)])[0]);
        }
        if let Some(reg)=reg {for (i,v) in results.into_iter().enumerate(){let (lo,hi)=self.split64(v);self.write(inst,Reg::V(reg+2*i as u8),lo,guard);self.write(inst,Reg::V(reg+2*i as u8+1),hi,guard);}}
        Ok(())
    }

    fn lds_wide_float(&mut self,p:V,data:V,cmp:Option<V>,kind:WideFloatAtomic,flush:bool)->V {
        use super::bitcode::Rmw;
        let pre=self.cur;let ty=self.s.m.int(64);let zero=self.s.m.int_const(ty,0);let init=self.s.m.atomic(pre,Rmw::Or,p,zero);
        let (lp,exit)=(self.s.m.new_block(),self.s.m.new_block());self.s.m.terminate(pre,Term::Br(lp));self.cur=lp;let old=self.s.m.phi(lp,ty);
        let new=self.atomic_float64_candidate(old,data,cmp,kind,flush);let prev=self.s.m.cmpxchg(lp,p,old,new);let done=self.s.m.cmp(lp,pred::EQ,prev,old);
        self.s.m.set_phi(old,vec![(init,pre),(prev,lp)]);self.s.m.terminate(lp,Term::CondBr(done,exit,lp));self.cur=exit;old
    }
    fn lds_wide_update(&mut self,p:V,data:V,extra:Option<V>,op:LdsWideUpdate)->V {
        use super::bitcode::Rmw;
        if let LdsWideUpdate::Native(rmw)=op{return self.s.m.atomic(self.cur,rmw,p,data);}
        let pre=self.cur;let ty=self.s.m.int(64);let zero=self.s.m.int_const(ty,0);let one=self.s.m.int_const(ty,1);
        let init=self.s.m.atomic(pre,Rmw::Or,p,zero);let (lp,exit)=(self.s.m.new_block(),self.s.m.new_block());self.s.m.terminate(pre,Term::Br(lp));self.cur=lp;
        let old=self.s.m.phi(lp,ty);
        let new=match op {
            LdsWideUpdate::Rsub=>self.s.m.bin(lp,Bin::Sub,data,old),
            LdsWideUpdate::Inc=>{let wrap=self.s.m.cmp(lp,pred::IUGE,old,data);let next=self.s.m.bin(lp,Bin::Add,old,one);self.s.m.select(lp,wrap,zero,next)},
            LdsWideUpdate::Dec=>{let empty=self.s.m.cmp(lp,pred::EQ,old,zero);let high=self.s.m.cmp(lp,pred::IUGT,old,data);let wrap=self.s.m.bin(lp,Bin::Or,empty,high);let next=self.s.m.bin(lp,Bin::Sub,old,one);self.s.m.select(lp,wrap,data,next)},
            LdsWideUpdate::MaskOr=>{let ones=self.s.m.int_const(ty,-1);let keep=self.s.m.bin(lp,Bin::Xor,data,ones);let old=self.s.m.bin(lp,Bin::And,old,keep);self.s.m.bin(lp,Bin::Or,old,extra.expect("mask bits"))},
            LdsWideUpdate::Native(_)=>unreachable!(),
        };
        let prev=self.s.m.cmpxchg(lp,p,old,new);let done=self.s.m.cmp(lp,pred::EQ,prev,old);self.s.m.set_phi(old,vec![(init,pre),(prev,lp)]);self.s.m.terminate(lp,Term::CondBr(done,exit,lp));self.cur=exit;old
    }

    // Re-read the actual bits after a competing lane wins. The comparison
    // itself is IEEE ordered equality, while CAS operates on raw bits.
    fn lds_float_add(&mut self,p:V,data:V)->V {
        use super::bitcode::Rmw;
        let pre=self.cur;let zero=self.s.m.i32(0);let init=self.s.m.atomic(pre,Rmw::Or,p,zero);
        let (lp,exit)=(self.s.m.new_block(),self.s.m.new_block());self.s.m.terminate(pre,Term::Br(lp));self.cur=lp;
        let old=self.s.m.phi(lp,self.s.t.i32);
        let (a,b)={let mut e=Scalar32Dxil{module:&mut self.s.m,block:lp};(flush_f32_word(&mut e,old),flush_f32_word(&mut e,data))};
        let a=self.as_float(a);let b=self.as_float(b);let f=self.s.m.bin(lp,Bin::Add,a,b);let bits=self.as_int(f);
        let new=flush_f32_word(&mut Scalar32Dxil{module:&mut self.s.m,block:lp},bits);
        let prev=self.s.m.cmpxchg(lp,p,old,new);let done=self.s.m.cmp(lp,pred::EQ,prev,old);self.s.m.set_phi(old,vec![(init,pre),(prev,lp)]);self.s.m.terminate(lp,Term::CondBr(done,exit,lp));self.cur=exit;old
    }
    fn lds_atomic_float_compare(&mut self,p:V,compare:V,data:V,flush:bool)->V {
        let pre=self.cur;
        let zero=self.s.m.i32(0);
        let init=self.s.m.atomic(pre,Rmw::Or,p,zero);
        let (lp,exit)=(self.s.m.new_block(),self.s.m.new_block());
        self.s.m.terminate(pre,Term::Br(lp));
        self.cur=lp;
        let old=self.s.m.phi(lp,self.s.t.i32);
        let new=self.atomic_float_candidate(old,compare,data,flush);
        let prev=self.s.m.cmpxchg(lp,p,old,new);
        let done=self.s.m.cmp(lp,pred::EQ,prev,old);
        self.s.m.set_phi(old,vec![(init,pre),(prev,lp)]);
        self.s.m.terminate(lp,Term::CondBr(done,exit,lp));
        self.cur=exit;
        old
    }

    // Do not issue even a dummy LDS load on an inactive/OOB lane: dword
    // zero might be written concurrently by a legitimate active lane.
    fn lds_checked_load(&mut self,p:V,valid:V)->V {
        let zero=self.s.m.i32(0);
        let at=self.begin_guarded(Some(valid));
        let value=self.s.m.load(self.cur,p);
        self.end_guarded(at,&[(value,zero)])[0]
    }

    // Atomic read (OR zero), then retry until the compare-exchange commits.
    // Do not return a value from a failed CAS, and do not cap valid contention.
    fn lds_integer_update(&mut self,p:V,data:V,op:LdsUpdate)->V {
        use super::bitcode::Rmw;
        let pre=self.cur;
        let zero=self.s.m.i32(0);
        let init=self.s.m.atomic(pre,Rmw::Or,p,zero);
        let (lp,exit)=(self.s.m.new_block(),self.s.m.new_block());
        self.s.m.terminate(pre,Term::Br(lp));
        let old=self.s.m.phi(lp,self.s.t.i32);
        let new=match op {
            LdsUpdate::ReverseSub=>self.s.m.bin(lp,Bin::Sub,data,old),
            LdsUpdate::Inc=>self.counter_next(lp,old,data,MemoryCounter::Inc),
            LdsUpdate::Dec=>self.counter_next(lp,old,data,MemoryCounter::Dec),
            LdsUpdate::Wrap(addend)=>{
                let fallback=self.s.m.bin(lp,Bin::Add,old,addend);
                conditional_sub_or_wrap(&mut Scalar32Dxil{module:&mut self.s.m,block:lp},old,data,fallback)
            }
            LdsUpdate::MaskOr(bits)=>{
                let ones=self.s.m.i32(u32::MAX);
                let keep=self.s.m.bin(lp,Bin::Xor,data,ones);
                let kept=self.s.m.bin(lp,Bin::And,old,keep);
                self.s.m.bin(lp,Bin::Or,kept,bits)
            }
        };
        let prev=self.s.m.cmpxchg(lp,p,old,new);
        let done=self.s.m.cmp(lp,pred::EQ,prev,old);
        self.s.m.set_phi(old,vec![(init,pre),(prev,lp)]);
        self.s.m.terminate(lp,Term::CondBr(done,exit,lp));
        self.cur=exit;
        old
    }

    /// `ds_add_u32` on the LDS dword at `p` with `data`, as a compare-exchange
    /// loop (`by_hash::EXCHANGED_ADDS`): the dword's value is read, and the sum
    /// is stored if the dword still holds it, else the loop goes round with
    /// what it holds. The value the sum was made from returns, as an atomic
    /// add's old value does.
    fn lds_exchanged_add(&mut self, p: V, data: V) -> V {
        let pre = self.cur;
        let zero=self.s.m.i32(0);
        let init=self.s.m.atomic(pre,Rmw::Or,p,zero);
        let (lp, exit) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(pre, Term::Br(lp));
        let i32t = self.s.t.i32;
        let old = self.s.m.phi(lp, i32t);
        let new = self.s.m.bin(lp, Bin::Add, old, data);
        let prev = self.s.m.cmpxchg(lp, p, old, new);
        let done = self.s.m.cmp(lp, pred::EQ, prev, old);
        self.s.m.set_phi(old, vec![(init, pre), (prev, lp)]);
        self.s.m.terminate(lp, Term::CondBr(done, exit, lp));
        self.cur = exit;
        old
    }

    /// `ds_max_f32` (`max`) or `ds_min_f32` on the LDS dword at `p` with
    /// the float bits `data`; the old bits return.
    ///
    /// DXIL has no float atomics on group-shared memory, so this is a
    /// compare-exchange loop around [`Lower::lds_float_pick`], which gives
    /// what RDNA2 writes (measured on gfx1036, reported on the pull
    /// request): an sNaN, data first, then memory, is written quieted;
    /// otherwise a NaN loses to a number (two quiet NaNs give the data);
    /// numbers compare as floats with -0 below +0.
    // shortcut: f32 denormals compare as kept; with the console's MODE
    // flushing them they would order as ±0 first (MODE is not modelled).
    fn lds_float_min_max(&mut self, p: V, data: V, max: bool) -> V {
        let pre = self.cur;
        let zero=self.s.m.i32(0);
        let init=self.s.m.atomic(pre,Rmw::Or,p,zero);
        let (lp, exit) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(pre, Term::Br(lp));
        let i32t = self.s.t.i32;
        let old = self.s.m.phi(lp, i32t);
        self.cur = lp;
        let new = self.lds_float_pick(old, data, max);
        let prev = self.s.m.cmpxchg(lp, p, old, new);
        let done = self.s.m.cmp(lp, pred::EQ, prev, old);
        self.s.m.set_phi(old, vec![(init, pre), (prev, lp)]);
        self.s.m.terminate(lp, Term::CondBr(done, exit, lp));
        self.cur = exit;
        old
    }

    /// What `ds_max_f32` (`max`) or `ds_min_f32` writes over the dword
    /// `mem` with `data` (float bits; see [`Lower::lds_float_min_max`]).
    fn lds_float_pick(&mut self, mem: V, data: V, max: bool) -> V {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        let (abs_mask, inf, quiet, zero) = (
            k(self, 0x7FFF_FFFF),
            k(self, 0x7F80_0000),
            k(self, 0x40_0000),
            k(self, 0),
        );
        let nan = |l: &mut Self, x: V| {
            let m = l.s.m.bin(c, Bin::And, x, abs_mask);
            l.s.m.cmp(c, pred::IUGT, m, inf)
        };
        let snan = |l: &mut Self, x: V| {
            let n = nan(l, x);
            let q = l.s.m.bin(c, Bin::And, x, quiet);
            let sig = l.s.m.cmp(c, pred::EQ, q, zero);
            l.s.m.bin(c, Bin::And, n, sig)
        };
        // A total order of the numbers as signed integers, -0 below +0:
        // negative floats' magnitude bits reversed.
        let key = |l: &mut Self, x: V| {
            let k31 = l.s.m.i32(31);
            let sign = l.s.m.bin(c, Bin::AShr, x, k31);
            let flip = l.s.m.bin(c, Bin::And, sign, abs_mask);
            l.s.m.bin(c, Bin::Xor, x, flip)
        };
        let (dk, mk) = (key(self, data), key(self, mem));
        let take = self
            .s
            .m
            .cmp(c, if max { pred::SGT } else { pred::SLT }, dk, mk);
        let r = self.s.m.select(c, take, data, mem);
        let (dn, mn) = (nan(self, data), nan(self, mem));
        // One NaN: the number; two quiet NaNs: the data.
        let r = self.s.m.select(c, mn, data, r);
        let both = self.s.m.bin(c, Bin::And, dn, mn);
        let only_data = {
            let t = self.s.m.bool(true);
            let not_both = self.s.m.bin(c, Bin::Xor, both, t);
            self.s.m.bin(c, Bin::And, dn, not_both)
        };
        let r = self.s.m.select(c, only_data, mem, r);
        // Signalling NaNs win, quieted: the data's first.
        let qm = self.s.m.bin(c, Bin::Or, mem, quiet);
        let sm = snan(self, mem);
        let r = self.s.m.select(c, sm, qm, r);
        let qd = self.s.m.bin(c, Bin::Or, data, quiet);
        let sd = snan(self, data);
        self.s.m.select(c, sd, qd, r)
    }

}


#[derive(Clone,Copy)]
enum LdsWideUpdate {Native(super::bitcode::Rmw),Rsub,Inc,Dec,MaskOr}
#[derive(Clone,Copy)]
enum LdsWide {Update(LdsWideUpdate),Compare,MaskOr,Pair,Float(WideFloatAtomic),Load(bool),Store(bool),Src2(LdsWideUpdate),Src2Float(WideFloatAtomic)}
fn lds_wide_transfer(name:&str)->Option<LdsWide>{Some(match name{
    "ds_read_b64"=>LdsWide::Load(false),"ds_read2_b64"|"ds_read2st64_b64"=>LdsWide::Load(true),
    "ds_write_b64"=>LdsWide::Store(false),"ds_write2_b64"|"ds_write2st64_b64"=>LdsWide::Store(true),_=>return None})}
fn lds_wide_src2(name:&str)->Option<LdsWide> {
    use LdsWideUpdate::*;
    use super::bitcode::Rmw;
    let update=match name {
        "ds_add_src2_u64"=>Native(Rmw::Add),"ds_sub_src2_u64"=>Native(Rmw::Sub),"ds_rsub_src2_u64"=>Rsub,
        "ds_inc_src2_u64"=>Inc,"ds_dec_src2_u64"=>Dec,
        "ds_min_src2_i64"=>Native(Rmw::Min),"ds_max_src2_i64"=>Native(Rmw::Max),
        "ds_min_src2_u64"=>Native(Rmw::UMin),"ds_max_src2_u64"=>Native(Rmw::UMax),
        "ds_and_src2_b64"=>Native(Rmw::And),"ds_or_src2_b64"=>Native(Rmw::Or),"ds_xor_src2_b64"=>Native(Rmw::Xor),"ds_write_src2_b64"=>Native(Rmw::Xchg),
        "ds_min_src2_f64"=>return Some(LdsWide::Src2Float(WideFloatAtomic::Min)),
        "ds_max_src2_f64"=>return Some(LdsWide::Src2Float(WideFloatAtomic::Max)),
        _=>return None,
    };Some(LdsWide::Src2(update))
}
fn lds_wide_op(name:&str)->Option<LdsWide> {
    if let Some(op)=lds_wide_src2(name){return Some(op);}
    use super::bitcode::Rmw;
    use LdsWideUpdate::*;
    if matches!(name,"ds_wrxchg2_rtn_b64"|"ds_wrxchg2st64_rtn_b64"){return Some(LdsWide::Pair);}
    let op=name.strip_prefix("ds_")?.replace("_rtn", "");
    let update=match op.as_str(){
        "add_u64"=>Native(Rmw::Add),"sub_u64"=>Native(Rmw::Sub),"rsub_u64"=>Rsub,"inc_u64"=>Inc,"dec_u64"=>Dec,
        "and_b64"=>Native(Rmw::And),"or_b64"=>Native(Rmw::Or),"xor_b64"=>Native(Rmw::Xor),
        "min_i64"=>Native(Rmw::Min),"max_i64"=>Native(Rmw::Max),"min_u64"=>Native(Rmw::UMin),"max_u64"=>Native(Rmw::UMax),
        "wrxchg_b64"=>Native(Rmw::Xchg),"cmpst_b64"=>return Some(LdsWide::Compare),"mskor_b64"=>return Some(LdsWide::MaskOr),
        "cmpst_f64"=>return Some(LdsWide::Float(WideFloatAtomic::Compare)),"min_f64"=>return Some(LdsWide::Float(WideFloatAtomic::Min)),"max_f64"=>return Some(LdsWide::Float(WideFloatAtomic::Max)),
        _=>return None,
    };Some(LdsWide::Update(update))
}

#[derive(Clone,Copy)]
enum LdsUpdate { ReverseSub, Inc, Dec, MaskOr(V), Wrap(V) }

enum LdsSrc2 {Native(Rmw),Update(LdsUpdate),FloatAdd,FloatMinMax(bool)}
fn lds_src2_integer(name:&str)->Option<LdsSrc2> {
    use LdsSrc2::*;
    Some(match name {
        "ds_add_src2_u32"=>Native(Rmw::Add),"ds_sub_src2_u32"=>Native(Rmw::Sub),"ds_rsub_src2_u32"=>Update(LdsUpdate::ReverseSub),
        "ds_inc_src2_u32"=>Update(LdsUpdate::Inc),"ds_dec_src2_u32"=>Update(LdsUpdate::Dec),
        "ds_min_src2_i32"=>Native(Rmw::Min),"ds_max_src2_i32"=>Native(Rmw::Max),"ds_min_src2_u32"=>Native(Rmw::UMin),"ds_max_src2_u32"=>Native(Rmw::UMax),
        "ds_and_src2_b32"=>Native(Rmw::And),"ds_or_src2_b32"=>Native(Rmw::Or),"ds_xor_src2_b32"=>Native(Rmw::Xor),"ds_write_src2_b32"=>Native(Rmw::Xchg),
        "ds_add_src2_f32"=>FloatAdd,"ds_min_src2_f32"=>FloatMinMax(false),"ds_max_src2_f32"=>FloatMinMax(true),_=>return None,
    })
}
fn lds_src2_delta(offset:u32)->Option<i32> {
    if offset==0 || offset>=0x8000{return None;}
    Some((i32::from(((offset as u16)<<1) as i16)>>1)*4)
}

fn lds_pair_offsets(offset0:u8,offset1:u8,words:u32,st64:bool)->[(u32,u32);2] {
    let scale=4*words*if st64 {64}else{1};
    [(u32::from(offset0)*scale,words),(u32::from(offset1)*scale,words)]
}
fn lds_last_start(words:u32,bytes:u32)->u32 {
    words.saturating_mul(4).saturating_sub(bytes)
}
#[cfg(test)]
mod nte2_lds_bounds_tests {
    use super::*;
    #[test]
    fn wide_lds_family_dispatch_and_storage_width() {
        for name in ["ds_add_u64","ds_sub_rtn_u64","ds_cmpst_rtn_b64","ds_mskor_b64","ds_wrxchg2st64_rtn_b64","ds_max_rtn_f64","ds_cmpst_f64"] {
            assert!(lds_wide_op(name).is_some(),"{name}");
        }
        for name in ["ds_read_b64","ds_write2st64_b64"] { assert!(lds_wide_transfer(name).is_some()); }
        for name in ["ds_add_u32","ds_read_b128"] { assert!(lds_wide_op(name).is_none()); }
        assert_eq!(lds_pair_offsets(1,255,2,false),[(8,2),(2040,2)]);
    }

    #[test]
    fn src2_immediate_offsets_exhaustive() {
        for offset in 0..=0xffffu32 {
            let expected=if offset==0 || offset>=0x8000 {None}else{Some((if offset>=0x4000 {offset as i32-0x8000}else{offset as i32})*4)};
            assert_eq!(lds_src2_delta(offset),expected);
        }
        assert!(lds_src2_integer("ds_add_src2_u32").is_some());
        assert!(lds_src2_integer("ds_add_src2_u64").is_none());
        for name in ["ds_add_src2_u64","ds_sub_src2_u64","ds_rsub_src2_u64","ds_inc_src2_u64","ds_dec_src2_u64","ds_min_src2_i64","ds_max_src2_i64","ds_min_src2_u64","ds_max_src2_u64","ds_and_src2_b64","ds_or_src2_b64","ds_xor_src2_b64","ds_write_src2_b64","ds_min_src2_f64","ds_max_src2_f64"] {
            assert!(lds_wide_src2(name).is_some(),"{name}");assert!(lds_wide_op(name).is_some(),"{name}");
        }
        for name in ["ds_add_src2_f32","ds_min_src2_f32","ds_max_src2_f32"] {assert!(lds_src2_integer(name).is_some());}
    }
    #[test]
    fn paired_exchange_offsets_scale_in_elements() {
        assert_eq!(lds_pair_offsets(1,255,1,false),[(4,1),(1020,1)]);
        assert_eq!(lds_pair_offsets(1,255,1,true),[(256,1),(65280,1)]);
        assert_eq!(lds_pair_offsets(1,255,2,true),[(512,2),(130560,2)]);
        assert_eq!(lds_pair_offsets(0,0,1,false),[(0,1),(0,1)]);
    }
    #[test]
    fn guest_lds_end_excludes_scratch() {
        for words in [1,16,8192,16384] {
            for bytes in [1,2,4] {
                let last=lds_last_start(words,bytes);
                assert_eq!(last+bytes,words*4);
                assert!(last<words*4);
            }
        }
    }
}
