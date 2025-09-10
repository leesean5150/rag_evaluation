from datasets import load_dataset
from rich.pretty import pprint
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
import torch
import dotenv
from langchain.docstore.document import Document
from langchain_experimental.text_splitter import SemanticChunker
from openai import OpenAI

def main():
    client = OpenAI()
    dataset = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation") 
    embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
    splitter = SemanticChunker(embeddings)
    
    for test_case in dataset:
        for document_arr in test_case["context"]["sentences"]:
            document = "".join(document_arr)
            response = client.chat.completions.create(
                model="gpt-5-nano",
                messages=[
                    {"role": "system", "content": "You are a websearch tool. Your goal is to find a wikipedia webpage that contains the contents that will be provided to you by the user and return this url to the user."},
                    {"role": "user", "content": document}
                ]
            ) 
            print(response)
        break
if __name__ == "__main__":
    dotenv.load_dotenv()
    main()

