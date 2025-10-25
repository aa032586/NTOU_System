from sqlalchemy import Column, Integer, String, ForeignKey, DateTime, TEXT, BIGINT, JSON, Float, Index
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from app.database import Base


def lazy_relationship(*args, **kwargs):
    return relationship(*args, uselist=True, **kwargs)


class User(Base):
    __tablename__ = "users"

    id = Column(String(36), primary_key=True, index=True, unique=True)
    created_at = Column(DateTime, default=func.now(), index=True)
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

    username = Column(String(32), unique=True)
    email = Column(String(64), unique=True)
    hashed_password = Column(String(256))

    role = lazy_relationship("UserRole", back_populates="user")
    address = lazy_relationship("Address", back_populates="user")
    profile = lazy_relationship("UserProfile", back_populates="user")
    posts = lazy_relationship("Posts", back_populates="user")
    comments = lazy_relationship("Comments", back_populates="user")


class UserProfile(Base):
    __tablename__ = "user_profiles"

    id = Column(String(36), primary_key=True, index=True, unique=True)
    created_at = Column(DateTime, default=func.now(), index=True)
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

    gender = Column(String(8))
    first_name = Column(String(16))
    last_name = Column(String(16))

    user_id = Column(String(36), ForeignKey("users.id"))
    user = lazy_relationship("User", back_populates="profile")


class UserRole(Base):
    __tablename__ = "user_roles"

    id = Column(String(36), primary_key=True, index=True, unique=True)
    created_at = Column(DateTime, default=func.now(), index=True)
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

    role_name = Column(Integer)

    user_id = Column(String(36), ForeignKey("users.id"))
    user = lazy_relationship("User", back_populates="role")


class Address(Base):
    __tablename__ = "addresses"

    id = Column(String(36), primary_key=True, index=True, unique=True)
    created_at = Column(DateTime, default=func.now(), index=True)
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

    street = Column(String(32))
    city = Column(String(32))
    state = Column(String(32))
    zipcode = Column(String(32))

    user_id = Column(String(36), ForeignKey("users.id"))
    user = lazy_relationship("User", back_populates="address")


class Posts(Base):
    __tablename__ = "posts"

    id = Column(String(36), primary_key=True, index=True, unique=True)
    created_at = Column(DateTime, default=func.now(), index=True)
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

    title = Column(String(64))
    content = Column(TEXT, nullable=False)

    user_id = Column(String(36), ForeignKey("users.id"))
    user = lazy_relationship("User", back_populates="posts")

    comments = lazy_relationship("Comments", back_populates="post")


class Comments(Base):
    __tablename__ = "comments"

    id = Column(String(36), primary_key=True, index=True, unique=True)
    created_at = Column(DateTime, default=func.now(), index=True)
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now())

    content = Column(TEXT, nullable=False)

    user_id = Column(String(36), ForeignKey("users.id"))
    user = lazy_relationship("User", back_populates="comments")

    post_id = Column(String(36), ForeignKey("posts.id"))
    post = lazy_relationship("Posts", back_populates="comments")


class Log(Base):
    __tablename__ = "logs"

    id = Column(BIGINT, primary_key=True, index=True, unique=True, autoincrement=True)
    created_at = Column(DateTime, default=func.now(), index=True)

    total_pods = Column(Integer)
    pods_in_error = Column(Integer)

    magic_key = Column(String(4), index=True)
    pod_name = Column(String(64), index=True)

    method = Column(String(16), index=True)
    path = Column(String(256), index=True)

    request_headers = Column(JSON)
    response_body = Column(TEXT)

    status_code = Column(Integer)
    processing_time = Column(Integer)


class LogCandleStick(Base):
    __tablename__ = "log_candle_sticks"

    id = Column(BIGINT, primary_key=True, index=True, unique=True, autoincrement=True)
    
    # Time window information (1-minute fixed resolution)
    window_start = Column(DateTime, index=True)  # Start of the 1-minute window
    window_end = Column(DateTime, index=True)    # End of the 1-minute window (window_start + 1 minute)
    
    # Service identification
    magic_key = Column(String(4), index=True)
    
    # Traditional OHLCV mapping for processing_time
    processing_time_open = Column(Integer)  # First processing_time in the minute
    processing_time_high = Column(Integer)  # Max processing_time in the minute
    processing_time_low = Column(Integer)   # Min processing_time in the minute
    processing_time_close = Column(Integer) # Last processing_time in the minute
    volume = Column(Integer)  # Number of requests in the minute
    
    # Statistical features for processing_time
    processing_time_mean = Column(Float)
    processing_time_median = Column(Float)
    processing_time_std = Column(Float)
    processing_time_p95 = Column(Float)  # 95th percentile
    processing_time_p99 = Column(Float)  # 99th percentile
    
    # Pod-related features
    avg_pods_total = Column(Float)
    
    # Error and status features
    success_count = Column(Integer)  # 2xx status codes
    client_error_count = Column(Integer)  # 4xx status codes
    server_error_count = Column(Integer)  # 5xx status codes
    error_rate = Column(Float)  # (4xx + 5xx) / total
    
    # Time-based features for seasonality detection
    hour_of_day = Column(Integer)  # 0-23
    day_of_week = Column(Integer)  # 0-6
    is_weekend = Column(Integer)   # 0 or 1
    
    # Composite index for efficient time-series queries
    __table_args__ = (
        Index('idx_magic_key_window', 'magic_key', 'window_start'),
    ) 