import os
import time
from datetime import datetime, timedelta, timezone
from typing import Annotated, Optional

import requests
from fastapi import APIRouter
from fastapi import Depends, HTTPException, status, Header
from fastapi.security import OAuth2PasswordRequestForm, OAuth2PasswordBearer, APIKeyHeader
from jose import JWTError, jwt
from sqlalchemy.orm import Session

import app.crud as crud
import app.models as model
import app.schemas as schemas
import app.utils as utils

router = APIRouter(prefix='/auth', tags=['Auth'])

SECRET_KEY = "09d25e094faa6ca2556c818166b7a9563b93f7099f6f0f4caa6cf63b88e8d3e7"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/signin")

api_key_header = APIKeyHeader(name='X-ADMIN-TOKEN', auto_error=False)


async def get_admin_user(token: str = Depends(api_key_header)):
    if token != os.getenv('ADMIN_TOKEN', 'admin'):
        raise HTTPException(status_code=403, detail="Invalid admin token")
    return token


def authenticate_user(db: Session, username: str, password: str):
    user = crud.get_user_by_username(db, username)
    if not user:
        return False
    if not utils.verify_password(password, user.hashed_password):
        return False
    return user


def create_access_token(data: dict, expires_delta: timedelta | None = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.now(timezone.utc) + expires_delta
    else:
        expire = datetime.now(timezone.utc) + timedelta(minutes=15)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt


async def get_current_user(token: Annotated[str, Depends(oauth2_scheme)],
                           db: Session = Depends(utils.get_db)) -> model.User:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )

    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM], options={"verify_exp": False})
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
        token_data = schemas.TokenData(username=username)
    except JWTError:
        raise credentials_exception

    user = crud.get_user_by_username(db=db, username=token_data.username)
    if user is None:
        raise credentials_exception

    return user


async def get_current_user_microservice(
        # token: Annotated[str, Depends(oauth2_scheme)],
        headers: Annotated[dict, Depends(utils.simulated_error)],
        token: Annotated[str, Header()],
        db: Session = Depends(utils.get_db)
) -> Optional[model.User]:
    url = os.getenv('AUTH_URL') + '/auth/id'
    
    # Add token to headers once, outside the loop
    headers.update({"Authorization": f"Bearer {token}"})
    
    # Use httpx for async requests with proper timeout
    import httpx
    import asyncio
    from fastapi.responses import JSONResponse
    
    # # Try to get user_id from cache first
    # user_id = None
    # redis_client = utils.get_redis_client()
    # try:
    #     cached_user_id = redis_client.get(f"auth_token:{token}")
    #     if cached_user_id:
    #         user_id = cached_user_id.decode('utf-8')
    #         # Use a more efficient query
    #         user = db.query(model.User).filter(model.User.id == user_id).first()
    #         if user:
    #             return user
    # except Exception:
    #     # Continue if Redis cache fails
    #     pass
    # finally:
    #     try:
    #         redis_client.close()
    #     except:
    #         pass
    
    # Increased timeout and retries since "the user can wait"
    max_tries = 5
    retry_delay = 0.5
    max_timeout = 10.0  # Increased timeout to 10 seconds
    
    # Use exponential backoff for retries
    async with httpx.AsyncClient(timeout=max_timeout) as client:
        for attempt in range(max_tries):
            try:
                response = await client.get(url, headers=headers)
                
                if response.status_code == 200:
                    user_id = response.json().get('id')
                    
                    # Cache the user_id for future requests (5 minute TTL)
                    try:
                        redis_client = utils.get_redis_client()
                        redis_client.setex(f"auth_token:{token}", 300, user_id)
                        redis_client.close()
                    except Exception:
                        # Continue even if caching fails
                        pass
                    
                    break
                    
                elif response.status_code == 500 and attempt < max_tries - 1:
                    # Exponential backoff: wait longer after each failure
                    current_delay = retry_delay * (2 ** attempt)
                    await asyncio.sleep(current_delay)
                    continue
                
                elif response.status_code == 429 and attempt < max_tries - 1:
                    # Rate limited - wait longer
                    await asyncio.sleep(retry_delay * 3)
                    continue
                    
                else:
                    raw_response = response.json()
                    raise HTTPException(status_code=response.status_code, 
                                       detail=raw_response.get('detail', {}))
                                       
            except (httpx.RequestError, httpx.TimeoutException) as e:
                if attempt < max_tries - 1:
                    # Exponential backoff for network errors too
                    current_delay = retry_delay * (2 ** attempt)
                    await asyncio.sleep(current_delay)
                    continue
                raise HTTPException(status_code=503, 
                                   detail=f"Auth service temporarily unavailable. Please try again later.")
    
    if not user_id:
        raise HTTPException(status_code=401, detail="Could not authenticate user")
    
    # Use a more efficient query
    user = db.query(model.User).filter(model.User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail=f"User: {user_id} not found")

    return user


@router.post("/signup", response_model=schemas.UserPayload)
async def create_user(payload: schemas.RegisterPayload, db: Session = Depends(utils.get_db)):
    user = crud.create_user(db=db, user=payload)
    num_of_digit = len(payload.password)
    hide_password = payload.password[:2] + '*' * (num_of_digit - 4) + payload.password[-2:]
    return schemas.UserPayload(
        username=user.username, email=user.email, password=hide_password
    )


@router.post("/signin", response_model=schemas.Token, dependencies=[Depends(utils.simulated_error)])
async def login_for_access_token(
        form_data: Annotated[OAuth2PasswordRequestForm, Depends()],
        db: Session = Depends(utils.get_db),
):
    user = authenticate_user(db, form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user.username}, expires_delta=access_token_expires
    )
    return schemas.Token(access_token=access_token, token_type="bearer")


@router.post("/refresh", response_model=schemas.Token, dependencies=[Depends(utils.simulated_error)])
async def refresh_token(current_user: model.User = Depends(get_current_user)):
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"username": current_user.username}, expires_delta=access_token_expires
    )
    return schemas.Token(access_token=access_token, token_type="bearer")


@router.get("/id", dependencies=[Depends(utils.simulated_error)])
async def read_users_me(current_user: model.User = Depends(get_current_user)):
    return {
        'id': current_user.id
    }


@router.post('/renewDB', dependencies=[Depends(get_admin_user)])
async def renew_db():
    from app.database import engine, drop_all_tables, create_all_tables

    drop_all_tables(engine)
    create_all_tables(engine)

    return {"message": "Database renewed successfully"}
