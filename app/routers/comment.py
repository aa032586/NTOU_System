from typing import Annotated, List

from fastapi import APIRouter, Depends, Path, Query
from sqlalchemy.orm import Session

import app.crud as crud
import app.schemas as schemas
import app.utils as utils
from app import models
from app.routers import auth

router = APIRouter(prefix='/comments', tags=['Comments'])


@router.get('/my', response_model=List[schemas.CommentResponse])
async def get_my_comments(
        current_user: models.User = Depends(auth.get_current_user_microservice),
        db: Session = Depends(utils.get_db)
):
    return crud.get_my_comments(db, current_user)


@router.post('/', response_model=schemas.CommentResponse)
async def create_comment(
        payload: schemas.CommentPayload,
        current_user: models.User = Depends(auth.get_current_user_microservice),
        db: Session = Depends(utils.get_db)
):
    return crud.post_comment(payload, db, current_user)


@router.get('/{post_id}', response_model=List[schemas.CommentResponse],
            dependencies=[Depends(auth.get_current_user_microservice)])
async def get_comments(
        post_id: Annotated[str, Path(..., title="The ID of the post")],
        db: Session = Depends(utils.get_db)
):
    return crud.get_comments(db, post_id)


@router.delete('/')
async def delete_comment(
        comment_id: Annotated[str, Query(..., title="The ID of the comment")],
        user: models.User = Depends(auth.get_current_user_microservice),
        db: Session = Depends(utils.get_db)
):
    crud.delete_comment(db, user, comment_id)
    return {'message': 'Comment deleted successfully'}


@router.put('/', response_model=schemas.CommentResponse)
async def update_comment(
        payload: schemas.TextOnlyPayload,
        comment_id: Annotated[str, Query(..., title="The ID of the comment")],
        user: models.User = Depends(auth.get_current_user_microservice),
        db: Session = Depends(utils.get_db)
):
    return crud.update_comment(db, user, payload, comment_id)
