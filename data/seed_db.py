import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import psycopg2
from config import DATABASE_URL

DDL = """
CREATE TABLE IF NOT EXISTS users (
    id          INTEGER PRIMARY KEY,
    name        VARCHAR(50)  NOT NULL,
    id_card     VARCHAR(20)  NOT NULL,
    phone       VARCHAR(20)  NOT NULL,
    created_at  DATE         NOT NULL
);

CREATE TABLE IF NOT EXISTS policies (
    id          INTEGER PRIMARY KEY,
    user_id     INTEGER      NOT NULL REFERENCES users(id),
    type        VARCHAR(20)  NOT NULL,
    amount      NUMERIC      NOT NULL,
    start_date  DATE         NOT NULL,
    end_date    DATE         NOT NULL,
    status      VARCHAR(10)  NOT NULL
);

CREATE TABLE IF NOT EXISTS claims (
    id           INTEGER PRIMARY KEY,
    policy_id    INTEGER      NOT NULL REFERENCES policies(id),
    user_id      INTEGER      NOT NULL REFERENCES users(id),
    amount       NUMERIC      NOT NULL,
    submit_date  DATE         NOT NULL,
    status       VARCHAR(10)  NOT NULL,
    description  TEXT
);

CREATE TABLE IF NOT EXISTS payments (
    id            INTEGER PRIMARY KEY,
    policy_id     INTEGER      NOT NULL REFERENCES policies(id),
    user_id       INTEGER      NOT NULL REFERENCES users(id),
    amount        NUMERIC      NOT NULL,
    payment_date  DATE         NOT NULL,
    method        VARCHAR(20)  NOT NULL
);
"""

SEED_DATA = """
INSERT INTO users VALUES
    (1, '张伟', '110101199001011234', '13800138001', '2020-01-15'),
    (2, '李娜', '110101199205152345', '13900139002', '2021-03-20'),
    (3, '王芳', '110101198807083456', '13700137003', '2019-11-08')
ON CONFLICT (id) DO NOTHING;

INSERT INTO policies VALUES
    (1, 1, '车险',   5000.00, '2025-01-01', '2026-01-01', 'active'),
    (2, 1, '健康险', 200000.00, '2024-06-01', '2025-06-01', 'expired'),
    (3, 2, '寿险',   500000.00, '2023-01-01', '2043-01-01', 'active'),
    (4, 3, '车险',   8000.00, '2025-03-15', '2026-03-15', 'active'),
    (5, 1, '健康险', 300000.00, '2025-06-01', '2026-06-01', 'active')
ON CONFLICT (id) DO NOTHING;

INSERT INTO claims VALUES
    (1, 1, 1, 3200.00,  '2025-03-10', 'approved',  '车辆碰撞损失'),
    (2, 5, 1, 15000.00, '2025-11-20', 'reviewing', '住院医疗费用'),
    (3, 4, 3, 500.00,   '2025-12-01', 'rejected',  '轻微剐蹭，低于免赔额')
ON CONFLICT (id) DO NOTHING;

INSERT INTO payments VALUES
    (1, 1, 1, 5000.00, '2025-01-01', '支付宝'),
    (2, 3, 2, 8500.00, '2023-01-01', '银行转账'),
    (3, 5, 1, 1200.00, '2025-06-01', '微信支付'),
    (4, 4, 3, 8000.00, '2025-03-15', '银行卡')
ON CONFLICT (id) DO NOTHING;
"""


def seed(database_url: str = None):
    url = database_url or DATABASE_URL
    conn = psycopg2.connect(url)
    conn.autocommit = False
    try:
        with conn.cursor() as cur:
            cur.execute(DDL)
            cur.execute(SEED_DATA)
        conn.commit()
        print("数据库初始化完成（PostgreSQL）")
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        conn.close()


if __name__ == "__main__":
    seed()
