"""Order handover service. SHADOW=1 logs what the learned policy would do while the simple rule stays in charge."""
import os, time, json, logging, collections
from fastapi import FastAPI
from pydantic import BaseModel, Field
from .policy import Policy
app = FastAPI(title='Order handover'); P = Policy(); N = collections.Counter(); LAT = collections.deque(maxlen=2000); log = logging.getLogger('handover')
class Order(BaseModel):
    order_id: str; est_prep: float = Field(ge=0, le=120); hour: int = Field(ge=0, le=23); minute: float; is_weekend: int = 0; zone: int; shop_load15: int = 0; shop_load60: int = 0; zone_load15: int = 0; ride: float = Field(ge=0, description='metres from restaurant to customer')
    h_wait: float | None = None; h_n: float = 0; h_est: float | None = None
class Courier(BaseModel):
    eta: float = Field(ge=0); cost: float; added: float; others: float = 0; stops: int = 0
class Ask(BaseModel):
    order: Order; waited: float = Field(ge=0, description='minutes since the order'); courier: Courier; second_gap: float = 9; near: int = 0; pending: int = 0; idle: int = 0; online: int = 0; promise: float; ride_minutes: float
@app.get('/health')
def health(): return dict(ok=True, policy='learned', shadow=os.environ.get('SHADOW', '0') == '1')
@app.get('/metrics')
def metrics(): s = sorted(LAT); return dict(decisions=dict(N), p99_ms=round(s[int(.99 * (len(s) - 1))], 2) if s else None)
@app.post('/decide')
def decide(a: Ask):
    t = time.perf_counter(); q = P.quantiles(a.order.model_dump()); r = P.decide(a.waited, q, a.courier.model_dump(), est=a.order.est_prep, second_gap=a.second_gap, near=a.near, pending=a.pending, idle=a.idle, online=a.online, promise=a.promise, ride=a.ride_minutes)
    if os.environ.get('SHADOW') == '1':
        z = P.rule; act = 'send' if a.waited + a.courier.eta >= q[z['q']] - z['buffer'] else 'hold'; r = dict(action=act, reason='shadow mode, simple rule in charge', source='rule', learned_would=r['action'])
    ms = (time.perf_counter() - t) * 1000; LAT.append(ms); N[f"{r['source']}:{r['action']}"] += 1; log.info(json.dumps(dict(order=a.order.order_id, waited=a.waited, ready=q, **r)))
    return dict(order_id=a.order.order_id, ready_minutes=dict(zip(['p10', 'p25', 'p50', 'p75', 'p90'], q)), **r, milliseconds=round(ms, 2))
