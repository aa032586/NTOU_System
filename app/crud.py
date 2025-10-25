from typing import List, Optional
from uuid import uuid4

from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app import models
from app import schemas
from app import utils


def get_user_by_username(db: Session, username: str) -> Optional[models.User]:
    return db.query(models.User).filter_by(username=username).first()


def create_user(db: Session, user: schemas.RegisterPayload) -> models.User:
    db_user = models.User(
        id=str(uuid4()),
        username=user.username, email=user.email, hashed_password=utils.hash_password(user.password)
    )

    try:
        db.add(db_user)
        db.commit()
        db.refresh(db_user)
    except IntegrityError as e:
        db.rollback()
        if 'username' in str(e.orig.args):
            raise HTTPException(status_code=400, detail="Username already exists")
        elif 'email' in str(e.orig.args):
            raise HTTPException(status_code=400, detail="Email already exists")
        else:
            raise HTTPException(status_code=500, detail=str(e))

    try:
        # Create user profile
        db_profile = models.UserProfile(
            id=str(uuid4()),
            first_name=user.first_name,
            last_name=user.last_name,
            gender=user.gender,
            user_id=db_user.id
        )
        db_address = models.Address(
            id=str(uuid4()),
            street=user.street,
            city=user.city,
            state=user.state,
            zipcode=user.zipcode,
            user_id=db_user.id
        )
        db_role = models.UserRole(
            id=str(uuid4()),
            role_name=0,
            user_id=db_user.id
        )

        db.add(db_profile)
        db.add(db_address)
        db.add(db_role)

        db.commit()

        db.refresh(db_profile)
        db.refresh(db_address)
        db.refresh(db_role)

    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=str(e))

    return db_user


def update_user_profile(db: Session, user: models.User, profile: schemas.ProfilePayload) -> schemas.ProfilePayload:
    user_profile = user.profile
    for key, value in profile.__dict__.items():
        setattr(user_profile, key, value)
    db.commit()
    db.refresh(user_profile)

    return schemas.ProfilePayload(
        gender=user_profile.gender, first_name=user_profile.first_name, last_name=user_profile.last_name
    )


def update_user_address(db: Session, user: models.User, address: schemas.AddressPayload) -> schemas.AddressPayload:
    user_address = user.address
    for key, value in address.__dict__.items():
        setattr(user_address, key, value)
    db.commit()
    db.refresh(user_address)

    return schemas.AddressPayload(
        street=user_address.street, city=user_address.city,
        state=user_address.state, zipcode=user_address.zipcode
    )


def create_post(db: Session, user: models.User, post: schemas.PostPayload) -> schemas.PostPayloadWithID:
    db_post = models.Posts(
        id=str(uuid4()),
        title=post.title,
        content=post.content,
        user_id=user.id
    )
    db.add(db_post)
    db.commit()
    db.refresh(db_post)

    return schemas.PostPayloadWithID(
        id=db_post.id,
        title=db_post.title,
        content=db_post.content
    )


def get_posts(db: Session, user: models.User, limit: int = 10) -> List[schemas.PostPayloadWithIDAndTime]:
    # Query directly with limit and order at the database level
    posts = db.query(models.Posts).\
            filter(models.Posts.user_id == user.id).\
            order_by(models.Posts.created_at.desc()).\
            limit(limit).\
            all()
    
    # Transform to schema objects after efficient query
    return [
        schemas.PostPayloadWithIDAndTime(
            id=post.id,
            title=post.title,
            content=post.content,
            created_at=str(post.created_at),
            updated_at=str(post.updated_at)
        ) for post in posts
    ]


def get_all_posts(db: Session, limit: int = 10) -> List[schemas.PostPayloadWithIDAndTime]:
    # get latest posts
    posts = db.query(models.Posts).order_by(models.Posts.created_at.desc()).limit(limit).all()
    # post_lists = []
    # for post in posts:
    #     post_lists.append(schemas.PostPayloadWithIDAndTime(
    #         id=post.id,
    #         title=post.title,
    #         content=post.content,
    #         created_at=str(post.created_at),
    #         updated_at=str(post.updated_at)
    #     ))

    return [
        schemas.PostPayloadWithIDAndTime(
            id=post.id,
            title=post.title,
            content=post.content,
            created_at=str(post.created_at),
            updated_at=str(post.updated_at)
        )
        for post in posts
    ]


def delete_post(db: Session, user: models.User, payload: schemas.PostsPayload) -> schemas.DeletePostsPayload:
    data = {}
    for pid in payload.posts_id:
        post = db.query(models.Posts).filter_by(user_id=user.id, id=pid).first()
        if post is None:
            data[pid] = schemas.StateEnum.failed
        else:
            data[pid] = schemas.StateEnum.success
            db.delete(post)
            db.commit()

    db.refresh(user)
    return schemas.DeletePostsPayload(data=data)


def update_post(db: Session, user: models.User, payload: schemas.PostPayloadWithID) -> schemas.PostPayloadWithIDAndTime:
    post = db.query(models.Posts).filter_by(user_id=user.id, id=payload.id).first()
    if post is None:
        raise HTTPException(status_code=404, detail="Post not found")
    for key, value in payload.__dict__.items():
        setattr(post, key, value)
    db.commit()
    db.refresh(post)
    return schemas.PostPayloadWithIDAndTime(id=post.id, title=post.title, content=post.content,
                                            created_at=str(post.created_at), updated_at=str(post.updated_at))


def post_comment(payload: schemas.CommentPayload, db: Session, user: models.User):
    # Check if Post exists
    post = db.query(models.Posts).filter_by(id=payload.post_id).first()
    if post is None:
        raise HTTPException(status_code=404, detail="Post not found")

    # Create Comment
    comment = models.Comments(id=str(uuid4()), post_id=payload.post_id, user_id=user.id, content=payload.comment)
    db.add(comment)
    db.commit()
    db.refresh(comment)

    return schemas.CommentResponse(
        post_id=comment.post_id, comment_id=comment.id, comment=comment.content, user_id=comment.user_id,
        created_at=comment.created_at.strftime('%Y-%m-%d %H:%M:%S'),
    )


def get_comments(db: Session, post_id: str):
    comments = db.query(models.Comments).filter_by(post_id=post_id).all()
    # comment_list = []
    # for comment in comments:
    #     comment_list.append(schemas.CommentResponse(
    #         post_id=comment.post_id, comment_id=comment.id, comment=comment.content, user_id=comment.user_id,
    #         created_at=comment.created_at.strftime('%Y-%m-%d %H:%M:%S')
    #     ))
    return [
        schemas.CommentResponse(
            post_id=comment.post_id,
            comment_id=comment.id,
            comment=comment.content,
            user_id=comment.user_id,
            created_at=comment.created_at.strftime('%Y-%m-%d %H:%M:%S')
        ) for comment in comments
    ]


def delete_comment(db: Session, user: models.User, comment_id: str):
    comment = db.query(models.Comments).filter_by(id=comment_id, user_id=user.id).first()
    if comment is None:
        raise HTTPException(status_code=404, detail="Comment not found")
    db.delete(comment)
    db.commit()


def update_comment(
        db: Session,
        user: models.User,
        payload: schemas.TextOnlyPayload,
        comment_id: str
) -> schemas.CommentResponse:
    comment = db.query(models.Comments).filter_by(id=comment_id, user_id=user.id).first()
    if comment is None:
        raise HTTPException(status_code=404, detail="Comment not found")

    comment.content = payload.data
    db.commit()
    db.refresh(comment)

    return schemas.CommentResponse(
        post_id=comment.post_id, comment_id=comment.id, comment=comment.content, user_id=comment.user_id,
        created_at=comment.created_at.strftime('%Y-%m-%d %H:%M:%S')
    )


def get_my_comments(db: Session, user: models.User) -> List[schemas.CommentResponse]:
    comments = db.query(models.Comments).filter_by(user_id=user.id).all()
    # comment_list = []
    # for comment in comments:
    #     comment_list.append(schemas.CommentResponse(
    #         post_id=comment.post_id, comment_id=comment.id, comment=comment.content, user_id=comment.user_id,
    #         created_at=comment.created_at.strftime('%Y-%m-%d %H:%M:%S')
    #     ))
    return [
        schemas.CommentResponse(
            post_id=comment.post_id,
            comment_id=comment.id,
            comment=comment.content,
            user_id=comment.user_id,
            created_at=comment.created_at.strftime('%Y-%m-%d %H:%M:%S')
        ) for comment in comments
    ]
