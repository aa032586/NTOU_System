import math
import os
import random
from typing import Annotated

import redis
from fastapi import HTTPException, Header, Depends, status
from fastapi.security import APIKeyHeader
from passlib.context import CryptContext

from app.database import SessionLocal

API_KEY_NAME = "X-ADMIN-TOKEN"
API_KEY = os.getenv("ADMIN_API_KEY", "admin")

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def hash_password(password: str):
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str):
    return pwd_context.verify(plain_password, hashed_password)


async def get_admin_user(
        api_key: Annotated[str, Depends(api_key_header)] = None,
):
    if api_key != API_KEY:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid api key"
        )


async def simulated_error(
        x_error_type: Annotated[
            str | None, Header(description="{type}:{value}, ex: `A:10`, `A:100`, `B:1000`")
        ] = None
):
    redis_client = get_redis_client()
    hostname = get_hostname()
    state = redis_client.get(f"{hostname}:error")
    if state is not None:
        ttl = redis_client.ttl(f"{hostname}:error")
        raise HTTPException(
            status_code=500,
            detail={
                'message': "Error is in progress",
                'ttl': ttl,
                'hostname': hostname
            }
        )

    packed_headers = {}

    if x_error_type:
        packed_headers['X-ERROR-TYPE'] = x_error_type
        try:
            key, value = x_error_type.split(':')
            value = int(value)
            # assert key in ['A', 'B'], "Invalid Error Type"
            if key not in ['A', 'B']:
                raise HTTPException(status_code=400, detail="Invalid Error Type")

            if key == 'A':
                # assert 10 <= value, "Invalid Error Value for A"
                if value < 10:
                    raise HTTPException(status_code=400, detail="Invalid Error Value for A")
            else:
                # assert value > 0, "Invalid Error Value for B"
                if value <= 0:
                    raise HTTPException(status_code=400, detail="Invalid Error Value for B")
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

        if key == 'A':
            exp = value % 10
            base = value // 10
            if random.uniform(0, 1) < base * math.pow(10, -exp):
                redis_client.set(f"{hostname}:error", 1, ex=random.randint(5, 25))
                raise HTTPException(
                    status_code=500,
                    detail={
                        'message': "Standalone error",
                        'hostname': hostname
                    })
        else:
            if invoke(value):
                redis_client.set(f"{hostname}:error", 2, ex=random.randint(5, 25))
                raise HTTPException(
                    status_code=500,
                    detail={
                        'message': "Accumulated error",
                        'hostname': hostname
                    })

    redis_client.close()

    return packed_headers


def invoke(threshold: int):
    r = get_redis_client()
    variable_name = get_hostname()
    acm = int(r.get(variable_name))
    if acm >= threshold:
        r.set(variable_name, 0)
        return True
    else:
        r.incr(variable_name)
        return False


def get_redis_client():
    client = redis.Redis(
        host=os.getenv('REDIS_HOST'),
        port=int(os.getenv('REDIS_PORT')),
        decode_responses=True
    )
    return client


def get_hostname():
    magic_key = os.getenv("MAGIC_KEY")
    variable_name = os.getenv('MY_POD_NAME', 'default')
    return f"{magic_key}:{variable_name}"
