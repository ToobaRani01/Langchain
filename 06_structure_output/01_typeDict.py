from typing import TypedDict


class Person(TypedDict):
    name: str
    age: int
    email: str


new_person : Person = {
    "name": "John Doe",
    "age": 30,
    "email": "john123@gmail.com"
}


print(new_person )

# specfic identifier for the key in the dictionary
print("Name : ", new_person["name"])
