from fastapi import APIRouter
from fastapi import Depends
from sqlalchemy.orm import Session

import app.crud as crud
import app.models as model
import app.schemas as schemas
import app.utils as utils
from app.routers import auth

router = APIRouter(
    prefix='/users',
    tags=['Users']
)


@router.get('/account', response_model=schemas.UserPayload)
async def get_user(
        current_user: model.User = Depends(auth.get_current_user_microservice)
):
    return schemas.UserPayload(
        username=current_user.username, email=current_user.email, password="********"
    )


@router.get('/profile', response_model=schemas.ProfilePayload)
async def get_user_profile(
        current_user: model.User = Depends(auth.get_current_user_microservice)
):
    user_profile = current_user.profile[0]
    return schemas.ProfilePayload(
        gender=user_profile.gender, first_name=user_profile.first_name, last_name=user_profile.last_name
    )


@router.get('/address', response_model=schemas.AddressPayload)
async def get_user_address(
        current_user: model.User = Depends(auth.get_current_user_microservice)
):
    user_address = current_user.address[0]
    return schemas.AddressPayload(
        street=user_address.street, city=user_address.city,
        state=user_address.state, zipcode=user_address.zipcode
    )


@router.get('/role', response_model=schemas.RolePayload)
async def get_user_role(
        current_user: model.User = Depends(auth.get_current_user_microservice)
):
    return schemas.RolePayload(role_name=current_user.role[0].role_name)


@router.put('/profile', response_model=schemas.ProfilePayload)
async def update_user_profile(
        profile: schemas.ProfilePayload,
        current_user: model.User = Depends(auth.get_current_user_microservice),
        db: Session = Depends(utils.get_db)
):
    return crud.update_user_profile(db, current_user, profile)


@router.put('/address', response_model=schemas.AddressPayload)
async def update_user_address(
        address: schemas.AddressPayload,
        current_user: model.User = Depends(auth.get_current_user_microservice),
        db: Session = Depends(utils.get_db)
):
    return crud.update_user_address(db, current_user, address)
