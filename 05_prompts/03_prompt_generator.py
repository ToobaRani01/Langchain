from langchain_core.prompts import PromptTemplate





# Define a dynamic prompt template with placeholders for user input variables

user_PromptTemplate = PromptTemplate(

    
    template=""""

    Please Summarize the Reasearch paper titled '{paper_title}' with the follwing Specifications:
    Explaination Style: {style_input}
    Explaination Length: {lenth_input}
    
    1. Mathematical Details:
        - Include mathematical equations, formulas, and derivations relevant to the research paper.
        - Explain the mathematical concepts in a clear and simple , intuitive code snipped where need.
        - Provide step-by-step explanations of the mathematical concepts and their applications in the context of the 
    
    2. Analogy:
        - Use analogies to explain complex concepts in a more relatable and understandable way.
        - If certain information is not available in the research paper, respond with "Information not available in the research paper."
        - Create analogies that connect the research paper's concepts to everyday experiences or familiar ideas.
        - Ensure that the analogies are accurate and effectively convey the intended meaning.
        - Ensure the summary is clear , accurate, and concise, providing a comprehensive overview of the research paper while adhering to the specified style and length requirements.

    """,
    input_variables = ["paper_title", "style_input", "lenth_input"],
    validate_template=True
)


user_PromptTemplate.save("prompt.json")

print("prompt save successfully ")