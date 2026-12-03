from redis import Redis
from app.config import Settings

class RateLimiter:
    def __init__(self, config: Settings, r: Redis):
        self.r = r
        self.config = config
        
    def rate(self, user_name: str) -> tuple[bool, int]:
        rate_key = f"rate:{user_name}"
        p = self.r.pipeline()
        
        p.incr(rate_key)
        p.expire(rate_key, self.config.rate_expire_sec, nx=True)
        p.ttl(rate_key)
        
        res = p.execute()
        
        if res[0] > self.config.rate_limit_per_min:
            return False, res[2]
        
        return True, -1