from sqlalchemy import create_engine, Column, String, DateTime, Boolean, Text, Integer
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import os

DATABASE_URL = os.getenv('DATABASE_URL')
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit= False, autoflush=False, bind=engine)
Base = declarative_base()


class Conversation(Base):
    __tablename__ = "chats"
    
    id= Column(Integer, primary_key=True)
    phone_numer = Column(String, index= True)
    message = Column(Text)
    response = Column(Text)
    is_from_user = Column(Boolean, default=True)
    timestamp = Column(DateTime, default = datetime.utcnow)

Base.metadata.create_all(bind=engine)