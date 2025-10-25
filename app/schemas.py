from enum import Enum
from typing import List, Dict

from pydantic import BaseModel, Field, EmailStr


class StateEnum(str, Enum):
    success = 'success'
    failed = 'failed'


class GenderEnum(str, Enum):
    male = 'male'
    female = 'female'


class LoginPayload(BaseModel):
    username: str = Field(default='admin', min_length=3, max_length=16)
    password: str = Field(default='admin1234', min_length=3, max_length=16)


class UserPayload(LoginPayload):
    email: EmailStr = Field(default='admin@example.com')


class ProfilePayload(BaseModel):
    gender: GenderEnum = Field(default='male', description='Gender')
    first_name: str = Field(default='John', description='First Name')
    last_name: str = Field(default='Anthony', description='Last Name')


class AddressPayload(BaseModel):
    street: str = Field(default='Main Street', description='Street Address')
    city: str = Field(default='New Taipei', description='City')
    state: str = Field(default='Taiwan', description='State')
    zipcode: str = Field(default='234', description='Zipcode')


class RegisterPayload(UserPayload, ProfilePayload, AddressPayload):
    pass


class Token(BaseModel):
    access_token: str
    token_type: str


class TokenData(BaseModel):
    username: str | None = None


class RolePayload(BaseModel):
    role_name: int = Field(default=0, description='Role Name')


class TextOnlyPayload(BaseModel):
    data: str = Field(default='Text Only')


class PostPayload(BaseModel):
    title: str = Field(default='Post Title', description='Post Title', max_length=64, min_length=6)
    content: str = Field(default='Post Content', description='Post Content', min_length=6)


class PostPayloadWithID(PostPayload):
    id: str = Field(description='Post ID')


class PostPayloadWithIDAndTime(PostPayloadWithID):
    created_at: str = Field(default='2021-01-01 12:00:00', description='Created At')
    updated_at: str = Field(default='2021-01-01 12:00:00', description='Updated At')
    id: str = Field(description='Post ID')


class PostsPayload(BaseModel):
    posts_id: List[str] = Field(description='Post IDs')


class DeletePostsPayload(BaseModel):
    data: Dict[str, StateEnum] = Field(default={1: 'success', 2: 'failed', 3: 'success'},
                                       description=' {post_id: state}')


class CommentPayload(BaseModel):
    post_id: str = Field(description='Post ID')
    comment: str = Field(default='Comment Content', description='Comment Content', min_length=6)


class CommentResponse(CommentPayload):
    comment_id: str = Field(description='Comment ID')
    user_id: str = Field(description='User ID')
    created_at: str = Field(default='2021-01-01 12:00:00', description='Created At')
