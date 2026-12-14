//! Submission lifetime protocol. CPU publication and retirement share one
//! gate; the GPU fence/relay code proves completion before calling it.
//! Atomic frontiers are read-only outside the gate. No destructor runs
//! while the gate is held, and no GPU wait is performed under it.
use std::collections::VecDeque;
use std::sync::{Mutex, atomic::{AtomicU64, Ordering}};

pub(crate) struct Timeline<T> {
    started: AtomicU64,
    finished: AtomicU64,
    pending: Mutex<VecDeque<(u64,T)>>,
}
impl<T> Timeline<T> {
    pub(crate) const fn new() -> Self {
        Self { started: AtomicU64::new(0), finished: AtomicU64::new(0),
            pending: Mutex::new(VecDeque::new()) }
    }
    pub(crate) fn started(&self) -> u64 { self.started.load(Ordering::Acquire) }
    pub(crate) fn finished(&self) -> u64 { self.finished.load(Ordering::Acquire) }
    /// Read the completion frontier first: observing a completion also
    /// observes its earlier begin. Concurrent new work may make the
    /// returned started frontier newer, which is conservative.
    pub(crate) fn snapshot(&self) -> (u64,u64) {
        let done = self.finished();
        (self.started(), done)
    }
    pub(crate) fn begin(&self) -> u64 {
        let _gate = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let n = self.started().checked_add(1).expect("submission epoch overflow");
        self.started.store(n, Ordering::Release);
        n
    }
    /// Linearize the retirement decision with begin and completion.
    /// Return the original object if it can go immediately; allocate a
    /// retirement wrapper only when the object really needs to wait.
    pub(crate) fn retire<U>(&self, value: U, wrap: impl FnOnce(U)->T) -> Option<U> {
        let mut q = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let stamp = self.started();
        if stamp <= self.finished() { return Some(value); }
        q.push_back((stamp,wrap(value)));
        None
    }
    /// Publish only a contiguous prefix already proven complete by the
    /// caller. Return ownership for destruction outside all timeline locks.
    pub(crate) fn complete(&self, first: u64, last: u64) -> Result<Vec<T>, &'static str> {
        let mut q = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if self.finished().checked_add(1) != Some(first) || first > last || last > self.started() {
            return Err("non-contiguous or unstarted submission completion");
        }
        let mut ready = Vec::new();
        while q.front().is_some_and(|(stamp,_)| *stamp <= last) {
            ready.push(q.pop_front().expect("checked front").1);
        }
        self.finished.store(last, Ordering::Release);
        Ok(ready)
    }
    pub(crate) fn stats(&self) -> [u64;2] {
        let q = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        [q.len() as u64, 0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn completion_never_skips_or_releases_future_work() {
        let t = Timeline::new();
        assert_eq!(t.retire(9, |n| n),Some(9));
        assert_eq!(t.begin(),1);
        assert_eq!(t.retire(11, |n| n),None);
        assert_eq!(t.begin(),2);
        assert_eq!(t.retire(22, |n| n),None);
        assert!(t.complete(2,2).is_err());
        assert!(t.complete(1,3).is_err());
        assert_eq!(t.snapshot(),(2,0));
        assert_eq!(t.complete(1,1).unwrap(),vec![11]);
        assert_eq!(t.stats(),[1,0]);
        assert!(t.complete(1,1).is_err());
        assert_eq!(t.complete(2,2).unwrap(),vec![22]);
        assert_eq!(t.snapshot(),(2,2));
        assert_eq!(t.stats(),[0,0]);
    }
    #[test]
    fn concurrent_retirement_and_completion_have_one_owner() {
        use std::sync::{Arc,Barrier};
        let t = Arc::new(Timeline::new());
        for i in 1..=256 {
            assert_eq!(t.begin(),i);
            let gate = Arc::new(Barrier::new(2));
            let (a,b) = std::thread::scope(|s| {
                let g = gate.clone();
                let r = s.spawn(|| { gate.wait(); t.retire(i, |n| n) });
                let c = s.spawn(move || { g.wait(); });
                c.join().unwrap();
                let ready = t.complete(i,i).unwrap();
                (r.join().unwrap(),ready)
            });
            let mut all = b;
            all.extend(a);
            assert_eq!(all,vec![i]);
            assert_eq!(t.stats(),[0,0]);
        }
    }
    #[test]
    fn prefix_batch_and_deferred_ownership() {
        let t = Timeline::new();
        for i in 1..=1000 { assert_eq!(t.begin(),i); assert_eq!(t.retire(i,|n|n),None); }
        assert_eq!(t.complete(1,700).unwrap(),(1..=700).collect::<Vec<_>>());
        assert_eq!(t.stats(),[300,0]);
        assert_eq!(t.complete(701,1000).unwrap(),(701..=1000).collect::<Vec<_>>());
    }
}
