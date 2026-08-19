from langchain_core.documents import Document


def add_metadata(doc,metadata):
    docum = [Document(page_content=d.page_content,metadata={
        "source":"https://demo.com/utl",
        "author":"prasanth"
    }) for d in doc]