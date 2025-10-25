from typing import List

from fastapi import APIRouter
from fastapi import Depends, Query
from sqlalchemy.orm import Session

import app.crud as crud
import app.models as model
import app.schemas as schemas
import app.utils as utils
from app.routers import auth

router = APIRouter(
    prefix='/posts',
    tags=['Posts']
)


@router.post('/', response_model=schemas.PostPayloadWithID)
async def create_post(
        post: schemas.PostPayload,
        current_user: model.User = Depends(auth.get_current_user_microservice),
        db: Session = Depends(utils.get_db)
):
    return crud.create_post(db, current_user, post)


@router.get('/', response_model=List[schemas.PostPayloadWithIDAndTime])
async def get_posts(
        current_user: model.User = Depends(auth.get_current_user_microservice),
        db: Session = Depends(utils.get_db),
        limit: int = Query(10, ge=1)
):
    return crud.get_posts(db, current_user, limit)


@router.get('/all', response_model=List[schemas.PostPayloadWithIDAndTime])
async def get_all_posts(
        current_user: model.User = Depends(auth.get_current_user_microservice),
        db: Session = Depends(utils.get_db),
        limit: int = Query(10, ge=1)
):
    return crud.get_all_posts(db, limit)


@router.delete('/', response_model=schemas.DeletePostsPayload)
async def delete_post(
        payload: schemas.PostsPayload,
        current_user: model.User = Depends(auth.get_current_user_microservice),
        db: Session = Depends(utils.get_db)
):
    return crud.delete_post(db, current_user, payload)


@router.put('/', response_model=schemas.PostPayloadWithIDAndTime)
async def update_post(
        post: schemas.PostPayloadWithID,
        current_user: model.User = Depends(auth.get_current_user_microservice),
        db: Session = Depends(utils.get_db)
):
    return crud.update_post(db, current_user, post)
