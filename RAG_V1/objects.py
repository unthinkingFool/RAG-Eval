from pydantic import BaseModel, Field

class ANSWER(BaseModel):
    answer : str =Field(description="answer generated for the question using the context")
    context:str=Field(description="Context which needed for the question asnwering ")