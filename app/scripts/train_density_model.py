# app/scripts/train_density_model.py
#
# Runner MANUAL untuk melatih ulang model density sekali jalan.
# Logika training sebenarnya ada di app/services/retrain_service.py
# supaya tidak ada duplikasi (format pkl & mapping centroid konsisten).
#
# Jalankan dari root project:
#   python -m app.scripts.train_density_model

import asyncio

from app.db.asyncpg_client import (
    init_db_pool,
    close_db_pool,
)
from app.services.retrain_service import retrain_density_model


async def main():
    await init_db_pool()
    try:
        # force=True -> abaikan guard ">500 record baru" untuk training manual
        updated = await retrain_density_model(force=True)
        if updated:
            print("🎉 Training manual selesai.")
        else:
            print("ℹ️ Training tidak dijalankan (data belum cukup).")
    finally:
        await close_db_pool()


if __name__ == "__main__":
    asyncio.run(main())
