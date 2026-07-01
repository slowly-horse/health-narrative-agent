"""
main.py — Entry point của toàn bộ backend
Đây là file đầu tiên chạy khi bạn khởi động server.
"""

"""Phần 1 — lifespan
Chạy code một lần khi server bật, một lần khi tắt. Bây giờ chỉ có print — nhưng sau này khi thêm database, cache, hay load AI model thì đặt vào đây. Lý do tách ra: không muốn kết nối DB mỗi lần có request, chỉ kết nối một lần khi khởi động.
Phần 2 — app = FastAPI(...)
Tạo ra ứng dụng. title và description không phải để đẹp — FastAPI tự động tạo trang docs tại /docs dùng những thông tin này. Bạn sẽ test API trực tiếp trên đó mà không cần Postman.
Phần 3 — CORS
Nếu không có phần này, browser sẽ block mọi request từ frontend sang backend vì khác port. Hiện tại allow_origins=["*"] cho phép tất cả — ổn cho development. Khi deploy production thì thay bằng domain thật.
Phần 4 — include_router
Đây là nơi "đăng ký" các route. Thay vì viết tất cả endpoint trong một file, mỗi nhóm tính năng có file route riêng. prefix="/api/v1" tự động thêm vào trước mọi route trong research.py — nên endpoint thật là /api/v1/research/symptom.
Phần 5 — Health check
Endpoint đơn giản để biết server còn sống. Khi deploy lên cloud, load balancer ping /health mỗi 30 giây — nếu không trả về 200 thì tự động restart container."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from app.api.v1.routes import research

# ─────────────────────────────────────────────
# 1. LIFESPAN — chạy khi server bật/tắt
# ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Code ở đây chạy MỘT LẦN khi server khởi động
    # Dùng để: kết nối DB, load model, khởi tạo cache...
    print("🚀 Health Research Engine đang khởi động...")
    yield
    # Code ở đây chạy MỘT LẦN khi server tắt
    # Dùng để: đóng kết nối DB, cleanup...
    print("👋 Server đang tắt, dọn dẹp tài nguyên...")


# ─────────────────────────────────────────────
# 2. APP INSTANCE — tạo ứng dụng FastAPI
# ─────────────────────────────────────────────
app = FastAPI(
    title="Health Research Engine",
    description="Deep research engine: symptom → knowledge nodes từ y văn khoa học",
    version="0.1.0",
    lifespan=lifespan,
)


# ─────────────────────────────────────────────
# 3. CORS — cho phép frontend gọi API
# ─────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    # Trong development: cho phép mọi origin
    # Trong production: thay bằng domain thật ["https://yourapp.com"]
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# 4. ROUTES — đăng ký các endpoint
# ─────────────────────────────────────────────
app.include_router(
    research.router,
    prefix="/api/v1",   # tất cả route trong research.py sẽ có prefix này
    tags=["Research"],  # nhóm trong docs tự động của FastAPI
)


# ─────────────────────────────────────────────
# 5. HEALTH CHECK — endpoint kiểm tra server sống
# ─────────────────────────────────────────────
@app.get("/", tags=["Health"])
async def root():
    """Kiểm tra server có đang chạy không."""
    return {
        "status": "ok",
        "service": "Health Research Engine",
        "version": "0.1.0",
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Dùng cho load balancer hoặc Docker healthcheck."""
    return {"status": "healthy"}