from pydantic import BaseModel, Field , EmailStr
from typing import Optional, Literal
import json

class Student(BaseModel):
    name : str = Field(..., description="The name of the student")
    age : int = Field(..., description="The age of the student")
    department : Optional[str] = Field(None , description="The department of the student in which he/ she  is enrolled")
    result: Optional[Literal["Pass", "Fail"]] = Field(None , description="The result of the student in the semester exam")
    email : EmailStr = Field(..., description="This contain email like abc@gmail.com")
    cgpa : float = Field(gt=0 , lt=4 , description="The result should be in range of 0 to 4 ")

# data of the student class 

student_data = {
    "name": 
    "John Doe",
    "age": 20,
    "department": "Computer Science",
    # "result": "Pass"
    "email" : "abc@gmail.com",
    "cgpa" : 3.9
    }


new_student = Student(**student_data)

# convert pydantic to dict 
dict_student = new_student.model_dump()
print(dict_student["age"])


# Convert dictionary into JSON string
student_json =  new_student.model_dump_json()
print(student_json)

# key remind is when save data in json file must convert into dict
# Save JSON into a file
with open("student.json", "w") as file:
    json.dump(dict_student, file, indent=4)