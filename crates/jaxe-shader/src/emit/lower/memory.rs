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
    fn memory_flat(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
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
        if *lds || !matches!(saddr, None | Some(Operand::Scalar { code: NULL, .. })) {
            return Err("a global address with a scalar base");
        }
        let Some(Operand::Vector { reg: areg, .. }) = *addr else {
            return Err("a global address not in VGPRs");
        };
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = inst.read(Reg::V(areg + k)).ok_or("a global address")?;
            l.i32_of(v)
        };
        let (lo, hi) = (word(self, 0)?, word(self, 1)?);
        let (lo, hi) = self.address_plus(lo, hi, i32::from(*offset));
        let guard = self.guard(b, i)?;
        let (i32t, res) = (self.s.t.i32, self.s.t.res_ret);
        let iu = self.s.m.undef(i32t);
        let align = self.s.m.i32(4);
        let name = inst.name();
        let count=|rest:&str| rest.strip_prefix("dword").and_then(|s| memory_word_count(s,true)).filter(|&n|n<=4).ok_or(name);
        if let Some(rest) = name.strip_prefix("global_load_") {
            let n = count(rest)?;
            let Some(Operand::Vector { reg, .. }) = *dst else {
                return Err("a global load result");
            };
            let words=self.memory_load_words(lo,hi,n,guard);
            for (k,x) in words.into_iter().enumerate() {
                self.write(inst,Reg::V(reg+k as u8),x,guard);
            }
            return Ok(());
        }
        if let Some(rest) = name.strip_prefix("global_store_") {
            let n = count(rest)?;
            let d = data.as_ref().ok_or("global store data")?;
            let vals = self.vgprs(inst, d, n)?;
            self.memory_store_words(lo,hi,&vals,guard);
            return Ok(());
        }
        let Some(op) = name.strip_prefix("global_atomic_") else {
            return Err(name);
        };
        let d = data.as_ref().ok_or("global atomic data")?;
        let v = self.vgprs(inst, d, 1)?[0];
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
        let (h, byte) = self.memory(lo, hi, guard);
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
            "fmin" | "fmax" => None,
            _ => return Err(name),
        };
        let at = self.begin_guarded(guard);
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
            None => {
                // A float minimum or maximum has no atomic operation on
                // the host: the dword is exchanged for the smaller (larger)
                // of itself and the value until no other thread got in
                // between. Each failed pass means another one's succeeded;
                // the limit only keeps a broken card from hanging.
                let head = self.cur;
                let mask = self.s.m.i8(1);
                let first = self.s.op(
                    head,
                    "rawBufferLoad.f32",
                    Attr::ReadOnly,
                    res,
                    139,
                    &[h, byte, iu, mask, align],
                );
                let first = self.s.m.extract(head, first, 0);
                let first = self.as_int(first);
                let (pass, done) = (self.s.m.new_block(), self.s.m.new_block());
                self.s.m.terminate(head, Term::Br(pass));
                self.cur = pass;
                let seen = self.s.m.phi(pass, i32t);
                let n = self.s.m.phi(pass, i32t);
                let (f32t, fv) = (self.s.t.f32, self.as_float(v));
                let fseen = self.as_float(seen);
                // `dx.op.binary`: FMax 35, FMin 36.
                let pick = if op == "fmin" { 36 } else { 35 };
                let wanted = self
                    .s
                    .op(pass, "binary.f32", Attr::ReadNone, f32t, pick, &[fseen, fv]);
                let wanted = self.as_int(wanted);
                let found = self.s.op(
                    pass,
                    "atomicCompareExchange.i32",
                    Attr::NoUnwind,
                    i32t,
                    79,
                    &[h, byte, iu, iu, seen, wanted],
                );
                let one = self.s.m.i32(1);
                let n1 = self.s.m.bin(pass, Bin::Add, n, one);
                let lost = self.s.m.cmp(pass, pred::NE, found, seen);
                let limit = self.s.m.i32(1 << 16);
                let more = self.s.m.cmp(pass, pred::IULT, n1, limit);
                let again = self.s.m.bin(pass, Bin::And, lost, more);
                self.s.m.terminate(pass, Term::CondBr(again, pass, done));
                let zero = self.s.m.i32(0);
                self.s.m.set_phi(seen, vec![(first, head), (found, pass)]);
                self.s.m.set_phi(n, vec![(zero, head), (n1, pass)]);
                self.cur = done;
                found
            }
        };
        let was = self.end_guarded(at, &[(was, old)])[0];
        if let Some(reg) = back {
            self.write(inst, Reg::V(reg), was, None);
        }
        Ok(())
    }

    // A batched raw access may not assume that consecutive guest pages
    // are backed by consecutive bytes of a single host resource. Preserve
    // the one-descriptor fast path for accesses wholly in one 64 KiB page.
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
        let count=inst.name().strip_prefix("s_load_dword").and_then(|s|memory_word_count(s,false))
            .ok_or("a scalar memory access by address")?;
        let word = |l: &mut Self, k: u8| -> Result<V, Why> {
            let v = inst.read(Reg::S(base + k)).ok_or("an address not in SGPRs")?;
            l.i32_of(v)
        };
        let (mut lo, mut hi) = (word(self, 0)?, word(self, 1)?);
        if !matches!(soffset, Operand::Scalar { code: NULL, .. }) {
            let so=self.operand(inst,&soffset)?;
            (lo,hi)=self.address_plus_unsigned(lo,hi,so);
        }
        let (lo,hi)=self.address_plus(lo,hi,offset);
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


// Scalar dword loads accept 1,2,4,8,16; vector global loads also accept x3.
fn memory_word_count(s:&str,vector:bool)->Option<u8> {
    Some(match s {
        ""=>1,"x2"=>2,"x3" if vector=>3,"x4"=>4,
        "x8" if !vector=>8,"x16" if !vector=>16,_=>return None,
    })
}
fn memory_last_start(n:u8)->u32 { (1<<16)-4*u32::from(n) }

#[cfg(test)]
mod nte2_memory_tests {
    use super::*;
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
