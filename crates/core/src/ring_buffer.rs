use crate::math::Vec2;

/// Timestamped palm anchor position and emitted relative pixel delta stored for
/// click-lookback anti-drift compensation.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MoveSample {
    pub time_s: f64,
    pub position: Vec2,
    pub dx: i32,
    pub dy: i32,
}

/// Fixed-capacity stack-allocated ring buffer with zero heap allocations.
#[derive(Debug, Clone)]
pub struct RingBuffer<T, const N: usize> {
    slots: [Option<T>; N],
    head: usize,
    len: usize,
}

impl<T, const N: usize> Default for RingBuffer<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const N: usize> RingBuffer<T, N> {
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: std::array::from_fn(|_| None),
            head: 0,
            len: 0,
        }
    }

    pub fn push(&mut self, item: T) {
        if N == 0 {
            return;
        }
        if self.len < N {
            let idx = (self.head + self.len) % N;
            self.slots[idx] = Some(item);
            self.len += 1;
        } else {
            self.slots[self.head] = Some(item);
            self.head = (self.head + 1) % N;
        }
    }

    pub fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot = None;
        }
        self.head = 0;
        self.len = 0;
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub const fn capacity(&self) -> usize {
        N
    }

    #[must_use]
    pub fn latest(&self) -> Option<&T> {
        if self.len == 0 || N == 0 {
            return None;
        }
        let idx = (self.head + self.len - 1) % N;
        self.slots[idx].as_ref()
    }

    #[must_use]
    pub fn oldest(&self) -> Option<&T> {
        if self.len == 0 || N == 0 {
            return None;
        }
        self.slots[self.head].as_ref()
    }

    pub fn iter(&self) -> impl Iterator<Item = &T> {
        (0..self.len).filter_map(move |offset| {
            let idx = (self.head + offset) % N;
            self.slots[idx].as_ref()
        })
    }

    pub fn iter_rev(&self) -> impl Iterator<Item = &T> {
        (0..self.len).rev().filter_map(move |offset| {
            let idx = (self.head + offset) % N;
            self.slots[idx].as_ref()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_overwrites_oldest_and_preserves_order() {
        let mut rb: RingBuffer<MoveSample, 16> = RingBuffer::new();
        assert_eq!(rb.capacity(), 16);
        assert!(rb.is_empty());

        for i in 0..20 {
            rb.push(MoveSample {
                time_s: i as f64 * 0.016,
                position: Vec2::new(i as f32, 0.0),
                dx: 1,
                dy: 0,
            });
        }

        assert_eq!(rb.len(), 16);
        assert_eq!(rb.oldest().map(|s| s.position.x), Some(4.0));
        assert_eq!(rb.latest().map(|s| s.position.x), Some(19.0));

        let forward: Vec<f32> = rb.iter().map(|s| s.position.x).collect();
        assert_eq!(forward, (4..20).map(|i| i as f32).collect::<Vec<_>>());

        let reverse: Vec<f32> = rb.iter_rev().map(|s| s.position.x).collect();
        assert_eq!(reverse, (4..20).rev().map(|i| i as f32).collect::<Vec<_>>());

        rb.clear();
        assert!(rb.is_empty());
        assert_eq!(rb.latest(), None);
        assert_eq!(rb.oldest(), None);
    }

    #[test]
    fn zero_capacity_ring_buffer_does_not_panic() {
        let mut rb: RingBuffer<i32, 0> = RingBuffer::new();
        rb.push(42);
        assert!(rb.is_empty());
        assert_eq!(rb.latest(), None);
        assert_eq!(rb.oldest(), None);
        assert_eq!(rb.iter().count(), 0);
    }
}
