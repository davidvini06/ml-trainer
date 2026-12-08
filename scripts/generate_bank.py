"""
Генератор банка задач «Практики».

Каждый тип задачи — функция gen_<тип>(rng) → dict. Ответ считается одним способом и перепроверяется вторым
(аналитика vs численный градиент, numpy vs sklearn/scipy, формула vs Fraction и т. п.). При расхождении — AssertionError,
задача в банк не попадает, генерация падает.

Запуск: npm run bank            — все блоки
        npm run bank -- b1      — один блок
Результат: src/data/bank/<блок>.json
"""
import json
import pathlib
import sys
import zlib

import numpy as np

from bank_common import dump_block
import bank_b01
import bank_b2
import bank_b3
import bank_b4
import bank_b5
import bank_b6
import bank_b7

OUT = pathlib.Path(__file__).resolve().parent.parent / "src" / "data" / "bank"

BLOCKS = {
    "b0": bank_b01.TYPES_B0,
    "b1": bank_b01.TYPES_B1,
    "b2": bank_b2.TYPES_B2,
    "b3": bank_b3.TYPES_B3,
    "b4": bank_b4.TYPES_B4,
    "b5": bank_b5.TYPES_B5,
    "b6": bank_b6.TYPES_B6,
    "b7": bank_b7.TYPES_B7,
}

N_PER_TYPE = 60


def build(block):
    types = BLOCKS[block]
    problems = []
    for type_id, (gen, n) in types.items():
        seen = set()
        k = 0
        attempt = 0
        while k < n:
            seed = zlib.crc32(type_id.encode()) * 1000 + attempt
            attempt += 1
            if attempt > n * 50:
                raise RuntimeError(f"{type_id}: не набралось {n} разных вариантов")
            rng = np.random.default_rng(seed)
            p = gen(rng)
            if p is None:
                continue
            key = p["statement"]
            if key in seen:
                continue
            seen.add(key)
            p["id"] = f"{type_id}-{k:03d}"
            p["type"] = type_id
            problems.append(p)
            k += 1
    dump_block(OUT / f"{block}.json", problems)
    print(f"✓ {block}: {len(problems)} задач, типов {len(types)}")


if __name__ == "__main__":
    which = sys.argv[1:] or list(BLOCKS)
    for b in which:
        build(b)
