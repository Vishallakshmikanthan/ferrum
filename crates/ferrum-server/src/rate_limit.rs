//! Thread-safe token-bucket rate limiter returning `Retry-After` hints on HTTP `429`.

use std::sync::Mutex;
use std::time::Instant;

#[derive(Debug)]
struct BucketState {
    tokens: f64,
    last_refill: Instant,
}

/// Fixed-capacity token-bucket rate limiter (`requests_per_minute`).
#[derive(Debug)]
pub struct RateLimiter {
    capacity: f64,
    refill_per_sec: f64,
    state: Mutex<BucketState>,
}

impl RateLimiter {
    /// Creates a new rate limiter allowing `rpm` requests per minute (burst = `rpm`).
    pub fn new(rpm: u32) -> Self {
        let cap = f64::from(rpm.max(1));
        Self {
            capacity: cap,
            refill_per_sec: cap / 60.0,
            state: Mutex::new(BucketState {
                tokens: cap,
                last_refill: Instant::now(),
            }),
        }
    }

    /// Consumes 1 request permit or returns the estimated whole-second `Retry-After` delay.
    pub fn check_and_consume(&self) -> Result<(), u64> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let now = Instant::now();
        let elapsed = now.duration_since(guard.last_refill).as_secs_f64();
        if elapsed > 0.0 {
            guard.tokens = (guard.tokens + elapsed * self.refill_per_sec).min(self.capacity);
            guard.last_refill = now;
        }

        if guard.tokens >= 1.0 {
            guard.tokens -= 1.0;
            Ok(())
        } else {
            let deficit = 1.0 - guard.tokens;
            let wait_secs = (deficit / self.refill_per_sec).ceil().max(1.0) as u64;
            Err(wait_secs)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_bucket_enforces_burst_limit_and_reports_retry_after() {
        let limiter = RateLimiter::new(2);
        assert!(limiter.check_and_consume().is_ok());
        assert!(limiter.check_and_consume().is_ok());
        let retry = limiter
            .check_and_consume()
            .expect_err("3rd immediate request must be rate limited");
        assert!(retry >= 1);
    }
}
