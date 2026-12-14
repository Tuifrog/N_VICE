impl<'a> Lower<'a> {
    // ---- instructions ----
    // ---- instructions ----

    fn inst(&mut self, b: usize, i: usize) -> Result<(), Stop> {
        let inst: &'a Inst = &self.x.p.blocks[b].insts[i];
        let offset = inst.machine.offset;
        self.cur_inst = i;
        let opcode = inst.machine.operation();
        let name = opcode.mnemonic().unwrap_or("");
        self.cur_site = (b, i);
        self.local_ok = matches!(opcode, Operation::SBcnt1I32B32 | Operation::SBcnt1I32B64)
            || matches!(opcode, Operation::SFf1I32B32 | Operation::SFf1I32B64)
            || matches!(opcode, Operation::VMbcntHiU32B32 | Operation::VMbcntLoU32B32);
        self.mask_ok = match self.mask_data {
            MaskData::Console => true,
            MaskData::Host => {
                matches!(opcode, Operation::SBcnt1I32B32 | Operation::SBcnt1I32B64)
                    || matches!(opcode, Operation::SFf1I32B32 | Operation::SFf1I32B64)
                    || matches!(opcode, Operation::VMbcntHiU32B32 | Operation::VMbcntLoU32B32)
                    || matches!(opcode, Operation::SCmpEqU32 | Operation::SCmpLgU32 | Operation::SCmpEqU64 | Operation::SCmpLgU64
                    )
            }
            // Mesh: only "do all lanes hold the first lane's value?" (`uniform_test`), which
            // each host wave answers for itself.
            MaskData::None => self.uniform_test(inst),
        };
        let effect = matches!(inst.fields, Fields::Exp { .. })
            || matches!(inst.fields, Fields::Flat { .. }) && !(name.starts_with("global_load_") || name.starts_with("flat_load_"))
            || matches!(name,"s_dcache_inv"|"s_dcache_wb"|"s_gl1_inv")
            || name.contains("store")
            || name.contains("atomic")
            || matches!(opcode,Operation::SBarrier|Operation::SSetregB32|Operation::SSetregImm32B32)
            || matches!(inst.fields, Fields::Ds { .. })
                && !(name.starts_with("ds_read")
                    || name.starts_with("ds_swizzle")
                    || name.contains("permute"));
        // Memory loads behind a branch a stripped form left out: skipped by a wave with no
        // lane left (`gone`), runs of them together. Stores and atomics are held off by
        // their guard; lane shuffles through the LDS instructions touch no memory.
        let load = !self.left.is_empty()
            && !effect
            && match &inst.fields {
                Fields::Smem { .. } | Fields::Buffer { .. } | Fields::Image { .. } => true,
                Fields::Flat { .. } => name.starts_with("global_load_") || name.starts_with("flat_load_"),
                Fields::Ds { .. } => name.starts_with("ds_read"),
                _ => false,
            };
        let live = if load {
            self.gone(b).map_err(|why| unsupported(offset, why))?.filter(|g| !g.ended).map(|g| g.live)
        } else {
            None
        };
        let mut lds_barrier = self.split_lds
            && opcode != Operation::DsNop
            && matches!(inst.fields, Fields::Ds { .. })
            && !(name.starts_with("ds_swizzle") || name.contains("permute"))
            && self.lds_meet.as_ref().is_none_or(|(all, _)| all[b]);
        if lds_barrier {
            // (not before a read where no write lies since they met, `lds_left_out`)
            let left = self.lds_left.reads.contains(&(b, i));
            self.lds_counts[usize::from(left)] += 1;
            lds_barrier = !left;
        }
        if live.is_none() || lds_barrier {
            self.close_span();
        }
        if lds_barrier {
            // the two host waves of a console wave meet before each LDS access: what the other
            // half wrote is visible, and what it still reads is not overwritten
            self.meets.push(b);
            self.emit_barrier(self.cur,BarrierScope::GroupLds);
        }
        if let Some(live) = live {
            // AMD BVH structure builder atomic ordering (ported from GPL-3.0 code;
        // another GPL-3.0 project builder_fences): ensures leaf/node writes before an atomic are visible
        // across threadgroups on AMD GPUs. Off by default on NVIDIA.
        if (name.starts_with("buffer_atomic") || name.starts_with("global_atomic"))
            && crate::spill::is_spilled(self.x.native)
            && bvh_fences_enabled()
        {
            self.memory_fence();
        }
        let r = match &inst.fields {
                Fields::Image { .. } if name.starts_with("image_bvh") => {
                    self.spanned(inst, live, |l| l.bvh(inst, b, i)).map_err(|why| unsupported(offset, why))?;
                    return Ok(());
                }
                Fields::Smem { .. } => self.spanned(inst, live, |l| l.smem(inst, (b, i))),
                Fields::Image { .. } => self.spanned(inst, live, |l| l.image(inst, b, i)),
                Fields::Buffer { .. } => self.spanned(inst, live, |l| l.buffer(inst, b, i)),
                Fields::Ds { .. } => self.spanned(inst, live, |l| l.ds(inst, b, i)),
                _ => self.spanned(inst, live, |l| l.flat(inst, b, i)),
            };
            if let Err(why) = r {
                self.invalidate_failed_results(inst,why);
            }
            return Ok(());
        }
        if let Some(s) = super::sites::Synthetic::of(&inst.machine) {
            return self.synthetic(inst, b, i, s).map_err(|why| unsupported(offset, why));
        }
        // AMD BVH structure builder atomic ordering (ported from GPL-3.0 code;
        // another GPL-3.0 project builder_fences): ensures leaf/node writes before an atomic are visible
        // across threadgroups on AMD GPUs. Off by default on NVIDIA.
        if (name.starts_with("buffer_atomic") || name.starts_with("global_atomic"))
            && crate::spill::is_spilled(self.x.native)
            && bvh_fences_enabled()
        {
            self.memory_fence();
        }
        // (`JAXE_MESH_COUNTS=exact`: the output counts follow the block's first barrier)
        let counts_here = opcode == Operation::SBarrier
            && matches!(self.mesh_counts, Some((at, _)) if at == b)
            && self.x.p.blocks[b].insts.iter().position(|i| i.machine.operation() == Operation::SBarrier) == Some(i);
        let r = match &inst.fields {
            _ if crate::ir::completion_wait(opcode) => {
                // A full zero wait orders prior writes conservatively. Host
                // SSA serializes register dependencies; no exact outstanding
                // counters or partial waits are modeled. A memory fence is
                // not a group execution rendezvous (which could deadlock).
                if full_memory_wait(opcode,&inst.fields) && self.s.threads.is_some() && self.s.mesh.is_none() {
                    if self.writes_uavs {self.emit_barrier(self.cur,BarrierScope::DeviceUav);}
                    if self.s.lds_dwords!=0 {self.emit_barrier(self.cur,BarrierScope::LdsFence);}
                }
                Ok(())
            }
            _ if self.made_of.evals.contains(&(b, i)) => self.make(inst, b, i),
            Fields::Sop { .. } => self.sop(inst),
            Fields::Sopp { imm } if opcode == Operation::SSendmsg && *imm & 0xF == GS_ALLOC_REQ => self.mesh_request(inst),
            Fields::Sopp { .. } if opcode == Operation::SBarrier && self.no_barrier.contains(&b) => Ok(()),
            Fields::Sopp { .. } if opcode == Operation::SBarrier => {
                // Thread-group sync with a shared-memory fence, and a UAV
                // fence when the program writes UAVs (the waits before an
                // s_barrier make those writes visible on the console).
                // Every one waits for the group (bit 0). A wait that some
                // thread of the group never reaches is undefined on the
                // host, and NVIDIA's waits for every thread; the console's
                // barrier is the wave's, and a wave that ended is not
                // waited for.
                self.meets.push(b);
                let scope=if self.writes_uavs {BarrierScope::GroupLdsUav} else {BarrierScope::GroupLds};
                self.emit_barrier(self.cur,scope);
                Ok(())
            }
            Fields::Sopp { imm } if crate::ir::benign_wave_control(opcode,*imm) => Ok(()),
            Fields::Sopp { .. } if crate::ir::ordinary_scheduler_hint(opcode) => Ok(()),
            Fields::Sopp { imm } if opcode==Operation::SClause && crate::ir::ordinary_clause(*imm)=>Ok(()),
            Fields::Sopp { .. } if matches!(opcode,Operation::SSethalt|Operation::SSetkill|Operation::STrap|Operation::SSendmsghalt) => {
                // A halt, kill/debug status update or trap is not a no-op;
                // reject even when the instruction defines no SSA result.
                return Err(unsupported(offset,"guest privileged wave control"));
            }
            Fields::Sopp { .. } => Ok(()),
            Fields::Smem { .. } => self.smem(inst, (b, i)),
            Fields::Valu(_) if matches!(opcode, Operation::VInterpMovF32 | Operation::VInterpP1F32 | Operation::VInterpP1llF16 | Operation::VInterpP1lvF16 | Operation::VInterpP2F16 | Operation::VInterpP2F32) => self.interp(inst, (b, i)),
            Fields::Valu(_) => self.valu(inst, b, i),
            Fields::Vintrp { .. } => self.interp(inst, (b, i)),
            // The ray and node test. A failure is a refusal at once: an
            // instruction without a side effect otherwise only stops the
            // program where its results are needed, and two trace programs
            // came out without their test that way.
            Fields::Image { .. } if name.starts_with("image_bvh") => {
                return self
                    .bvh(inst, b, i)
                    .map_err(|why| unsupported(offset, why));
            }
            Fields::Image { .. } => self.image(inst, b, i),
            Fields::Buffer { .. } => self.buffer(inst, b, i),
            Fields::Exp { .. } => self.export(b, i),
            Fields::Ds { .. } => self.ds(inst, b, i),
            Fields::Flat { .. } if name.starts_with("global_") || name.starts_with("flat_") => self.flat(inst, b, i),
            Fields::Flat { .. } => Err("flat memory"),
        };
        if counts_here && r.is_ok() {
            // a group barrier of its own, whatever became of the title's (left out, fences
            // only, or waves ordered by other means): the request in shared memory is seen
            self.emit_barrier(self.cur,BarrierScope::GroupLds);
            self.mesh_counts_now();
        }
        match r {
            Ok(()) => Ok(()),
            Err(why) if effect => Err(unsupported(offset, why)),
            Err(why) => {
                self.invalidate_failed_results(inst,why);
                Ok(())
            }
        }
    }

    /// Failed lowering must not leave a usable uniform value or lane
    /// predicate behind, even if the emitter published a prefix of results.
    fn invalidate_failed_results(&mut self,inst:&Inst,why:Why) {
        for &(_,v) in &inst.writes {
            self.vals.insert(v,Val::Missing(why));
            self.floats.remove(&v);
            self.made.remove(&v);
            self.free.remove(&v);
            self.free_bits.remove(&v);
            self.lane_bits.remove(&v);
            self.lane_fail.insert(v,why);
        }
    }

    /// An instruction that makes a value of scalars ([`scalar_made`]): evaluated in every
    /// lane, whatever EXEC, on the numbers its VGPR operands were made as. The result is the
    /// same in every lane of the console wave (`made`); the register takes it in the lanes in
    /// EXEC, which hold exactly those operands, and keeps its value in the others.
    fn make(&mut self, inst: &'a Inst, b: usize, i: usize) -> Result<(), Why> {
        let guard = self.guard(b, i)?;
        let operands: Vec<u8> = match &inst.fields {
            // Use the same operand graph as the uniform-value proof:
            // every dword of a wide source and implicit accumulators.
            Fields::Valu(_) => super::made::operands(self.x.p,inst)
                .into_iter()
                .filter_map(|reg| match reg {
                    Reg::V(reg) => Some(reg),
                    _ => None,
                })
                .collect(),
            Fields::Buffer { addr: Operand::Vector { reg, dwords }, offen, idxen, .. } if *offen || *idxen => {
                (*reg..*reg + *dwords).collect()
            }
            Fields::Image { addr, .. } => addr
                .iter()
                .flat_map(|op| match *op {
                    Operand::Vector { reg, dwords } => reg..reg + dwords,
                    _ => 0..0,
                })
                .collect(),
            _ => Vec::new(),
        };
        let mut own = Vec::new();
        for reg in operands {
            if let Some(y) = inst.read(Reg::V(reg))
                && let Some(&m) = self.made.get(&y)
                && !own.iter().any(|o: &(Value, Option<Val>, Option<V>)| o.0 == y)
            {
                own.push((y, self.vals.insert(y, Val::I32(m)), self.floats.remove(&y)));
            }
        }
        self.unguarded = true;
        let r = match &inst.fields {
            Fields::Valu(_) => self.valu(inst, b, i),
            Fields::Image { .. } => self.image(inst, b, i),
            _ => self.buffer(inst, b, i),
        };
        self.unguarded = false;
        for (y, val, float) in own {
            match val {
                Some(val) => self.vals.insert(y, val),
                None => self.vals.remove(&y),
            };
            match float {
                Some(float) => self.floats.insert(y, float),
                None => self.floats.remove(&y),
            };
        }
        r?;
        for &(reg, w) in &inst.writes {
            let Some(&Val::I32(x)) = self.vals.get(&w) else {
                return Err("a value made of scalars without a number");
            };
            self.made.insert(w, x);
            if let Some(g) = guard {
                let o = inst.read(reg);
                let read = o.is_some_and(|o| self.read_phis.contains(&o));
                let old = match o.map(|o| self.i32_of(o)) {
                    Some(Ok(o)) => o,
                    _ => self.s.m.i32(0),
                };
                // (keeping a join does not make it read, as in `write_placed`)
                if let Some(o) = o.filter(|_| !read) {
                    self.read_phis.remove(&o);
                }
                let v = self.s.m.select(self.cur, g, x, old);
                self.vals.insert(w, Val::I32(v));
                self.floats.remove(&w);
            }
        }
        Ok(())
    }

    fn emit_barrier(&mut self,block:usize,scope:BarrierScope) {
        let mode=self.s.m.i32(scope.mode());
        let void=self.s.t.void;
        self.s.op(block,"barrier",Attr::NoDuplicate,void,80,&[mode]);
    }

    /// The two host waves of a console wave meet (a group barrier with a shared-memory
    /// fence): LDS writes before are seen by reads after.
    fn lds_meeting(&mut self) {
        self.meets.push(self.cur_ir);
        self.emit_barrier(self.cur,BarrierScope::GroupLds);
    }

    /// UAV device memory fence (`dx.op.barrier` mode `2`): makes prior buffer
    /// writes visible across all thread groups before subsequent accesses.
    fn memory_fence(&mut self) {
        self.emit_barrier(self.cur,BarrierScope::DeviceUav);
    }

    /// Whether `v` is a register no program reads as a number: a descriptor dword without
    /// a host value ([`Self::stale`]), a lane mask's dword (outside compute, where a ballot
    /// gives the mask as data), or a join of only such values. Compiled code joins numbers
    /// with numbers: where one of these meets numbers at a join, the register is dead on
    /// that path (a variable set in one arm of a branch, its use behind a flag kept in a
    /// VGPR).
    fn dead(&self, v: Value, seen: &mut Vec<Value>) -> bool {
        if self.stale.contains(&v) {
            return true;
        }
        let st = self.x.st;
        if self.mask_data != MaskData::Console
            && (st.masks.contains_key(&v) || st.highs.contains_key(&v))
        {
            return true;
        }
        let Some(&(b, i)) = self.phi_at.get(&v) else {
            return false;
        };
        if seen.contains(&v) {
            return true;
        }
        seen.push(v);
        self.x.p.blocks[b].phis[i]
            .args
            .iter()
            .all(|&a| self.dead(a, seen))
    }

    /// `s_bcnt1_i32_b*` of the lanes that differ from the first lane's value:
    /// `v_readfirstlane_b32 s, v`, `v_cmp_eq_u32 m, s, v`, `s_xor_b* d, m, exec`. The
    /// compiler tests a value for being the same in the whole wave this way, to take a
    /// scalar path; both paths give each lane the same result, so the lanes of a host
    /// wave may ask it of their own first lane, whatever the wave's size.
    fn uniform_test(&self, inst: &Inst) -> bool {
        let p = self.x.p;
        let writer = |v: Value| -> Option<&'a Inst> {
            let b = *self.def_block.get(&v)?;
            p.blocks[b]
                .insts
                .iter()
                .find(|i| i.writes.iter().any(|w| w.1 == v))
        };
        let scalar = |i: &Inst, op: &Operand| match *op {
            Operand::Scalar { code, .. } if code != NULL && code != EXEC => i.read(Reg::S(code)),
            _ => None,
        };
        if !matches!(inst.machine.operation(), Operation::SBcnt1I32B32 | Operation::SBcnt1I32B64) {
            return false;
        }
        let Fields::Sop { src, .. } = &inst.fields else {
            return false;
        };
        let Some(xor) = src.first().and_then(|o| scalar(inst, o)).and_then(writer) else {
            return false;
        };
        let Fields::Sop { src, .. } = &xor.fields else {
            return false;
        };
        if !matches!(xor.machine.operation(), Operation::SXorB64 | Operation::SXorB32)
            || !src
                .iter()
                .any(|o| matches!(o, Operand::Scalar { code: EXEC, .. }))
        {
            return false;
        }
        let Some(cmp) = src.iter().find_map(|o| scalar(xor, o)).and_then(writer) else {
            return false;
        };
        let Fields::Valu(f) = &cmp.fields else {
            return false;
        };
        if !matches!(cmp.machine.operation(), Operation::VCmpEqU32 | Operation::VCmpEqI32) || f.sdwa.is_some() || f.dpp.is_some() {
            return false;
        }
        let lanes = f.src.iter().find_map(|o| match *o {
            Operand::Vector { reg, .. } => cmp.read(Reg::V(reg)),
            _ => None,
        });
        let first = f.src.iter().find_map(|o| scalar(cmp, o)).and_then(writer);
        lanes.is_some()
            && first.is_some_and(|fl| {
                fl.machine.operation() == Operation::VReadfirstlaneB32
                    && matches!(&fl.fields, Fields::Valu(g)
                        if matches!(g.src.first(), Some(&Operand::Vector { reg, .. })
                            if fl.read(Reg::V(reg)) == lanes))
            })
    }

    fn is_mask(&self, v: Option<Value>) -> bool {
        v.is_some_and(|v| self.x.st.masks.contains_key(&v))
    }

}


#[derive(Clone,Copy)]
enum BarrierScope { GroupLds, GroupLdsUav, DeviceUav, LdsFence }
fn full_memory_wait(opcode:Operation,fields:&Fields)->bool {
    opcode==Operation::SWaitIdle || opcode==Operation::SWaitcnt && matches!(fields,Fields::Sopp{imm:0})
}
impl BarrierScope {
    fn mode(self)->u32 {
        match self {
            Self::GroupLds=>MEETING_MODE,
            Self::GroupLdsUav=>1|2|8,
            Self::DeviceUav=>2,
            Self::LdsFence=>8,
        }
    }
}
fn uav_write_name(name:&str,flat:bool)->bool {
    if flat {name.starts_with("global_store_") || name.starts_with("global_atomic_") || name.starts_with("flat_store_") || name.starts_with("flat_atomic_")}
    else {name.contains("store") || name.contains("atomic")}
}
#[cfg(test)]
mod nte2_barrier_tests {
    use super::*;
    #[test]
    fn global_writes_need_uav_visibility() {
        assert!(uav_write_name("global_store_dwordx4",true));
        assert!(uav_write_name("global_atomic_add",true));
        assert!(!uav_write_name("global_load_dword",true));
        assert!(uav_write_name("flat_store_dword",true));
        assert!(uav_write_name("flat_atomic_add",true));
        assert!(uav_write_name("buffer_store_dword",false));
        assert!(uav_write_name("image_atomic_add",false));
        assert_eq!(BarrierScope::GroupLds.mode(),1|8);
        assert_eq!(BarrierScope::GroupLdsUav.mode(),1|2|8);
        assert_eq!(BarrierScope::DeviceUav.mode(),2);
        assert_eq!(BarrierScope::LdsFence.mode(),8);
        assert!(full_memory_wait(Operation::SWaitcnt,&Fields::Sopp{imm:0}));
        assert!(!full_memory_wait(Operation::SWaitcnt,&Fields::Sopp{imm:1}));
        assert!(full_memory_wait(Operation::SWaitIdle,&Fields::Sopp{imm:0}));
        assert!(!full_memory_wait(Operation::SBarrier,&Fields::Sopp{imm:0}));
    }
}
