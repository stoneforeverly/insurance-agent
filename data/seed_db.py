import sqlite3
import os

DB_DIR = os.path.join(os.path.dirname(__file__), "..", "db")
DB_PATH = os.path.join(DB_DIR, "insurance.db")


def seed():
    os.makedirs(DB_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    c.executescript("""
    DROP TABLE IF EXISTS payments;
    DROP TABLE IF EXISTS claims;
    DROP TABLE IF EXISTS policies;
    DROP TABLE IF EXISTS users;

    CREATE TABLE users (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        id_card TEXT NOT NULL,
        phone TEXT NOT NULL,
        created_at TEXT NOT NULL
    );

    CREATE TABLE policies (
        id INTEGER PRIMARY KEY,
        user_id INTEGER NOT NULL,
        type TEXT NOT NULL,
        amount REAL NOT NULL,
        start_date TEXT NOT NULL,
        end_date TEXT NOT NULL,
        status TEXT NOT NULL
    );

    CREATE TABLE claims (
        id INTEGER PRIMARY KEY,
        policy_id INTEGER NOT NULL,
        user_id INTEGER NOT NULL,
        amount REAL NOT NULL,
        submit_date TEXT NOT NULL,
        status TEXT NOT NULL,
        description TEXT
    );

    CREATE TABLE payments (
        id INTEGER PRIMARY KEY,
        policy_id INTEGER NOT NULL,
        user_id INTEGER NOT NULL,
        amount REAL NOT NULL,
        payment_date TEXT NOT NULL,
        method TEXT NOT NULL
    );

    INSERT INTO users VALUES
        (1, '张伟', '110101199001011234', '13800138001', '2020-01-15'),
        (2, '李娜', '110101199205152345', '13900139002', '2021-03-20'),
        (3, '王芳', '110101198807083456', '13700137003', '2019-11-08');

    INSERT INTO policies VALUES
        (1, 1, '车险', 5000.00, '2025-01-01', '2026-01-01', 'active'),
        (2, 1, '健康险', 200000.00, '2024-06-01', '2025-06-01', 'expired'),
        (3, 2, '寿险', 500000.00, '2023-01-01', '2043-01-01', 'active'),
        (4, 3, '车险', 8000.00, '2025-03-15', '2026-03-15', 'active'),
        (5, 1, '健康险', 300000.00, '2025-06-01', '2026-06-01', 'active');

    INSERT INTO claims VALUES
        (1, 1, 1, 3200.00, '2025-03-10', 'approved', '车辆碰撞损失'),
        (2, 5, 1, 15000.00, '2025-11-20', 'reviewing', '住院医疗费用'),
        (3, 4, 3, 500.00, '2025-12-01', 'rejected', '轻微剐蹭，低于免赔额');

    INSERT INTO payments VALUES
        (1, 1, 1, 5000.00, '2025-01-01', '支付宝'),
        (2, 3, 2, 8500.00, '2023-01-01', '银行转账'),
        (3, 5, 1, 1200.00, '2025-06-01', '微信支付'),
        (4, 4, 3, 8000.00, '2025-03-15', '银行卡');
    """)

    conn.commit()
    conn.close()
    print(f"数据库初始化完成：{DB_PATH}")


if __name__ == "__main__":
    seed()
