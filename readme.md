### Documentation-intelligence-chatbot-Project

## Project workflow

* User will upload the files that need to analyze.
* Ask questions about the documents.
* chatbot will answer the questions based on the documents that user provided.

## Live Demo

- **Frontend:** https://doc-bot-beryl.vercel.app/
- **FastAPI Backend (swagger):** https://doc-bot-beryl.vercel.app/docs
- **Github repository:** https://github.com/f4789343-pixel/Documentation_AI.git
# Screenshot

### Main Dashboard
![Dashboard](<Screenshot 2026-12-25 124202.png>)

### Optimization time(on average)
**single text file**

- **documet loading time:** 0.01s
- **chunking time:** 0.00s
- **embedings&storage time:** 2.30
- **retrieving time:** 0.00
- **LLM response time:** 2.90s

**multiple files**
- **documet loading time:** 0.10s
- **chunking time:** 0.19s
- **embedings&storage time:** 28.77s
- **retrieving time:** 0.26s (depends on question)
- **LLM response time:** 2.53s (depends on question)

* Initial requests may take longer to respond cause of free vercel host.
* generation timing is also vary by questions and server availability.
* Upload time is varied by file size, multiple files may take more time.
## implementation
* Load the documents using langchain_community.document_loaders
* created splits for each document using the longchain RecursiveCharcterTextsplitter
* Generate embeddings with hugging_face embeddings
* Store vectors in an in-memory Chroma collection to avoid writes to Vercel's read-only application filesystem.
* Use the stored vectors to search meanings in data, used mmr retriever.
* To search based on user's question keywords, used BM25 retriever.
* To search meaning, patterns with similar keywords search, I used hybrid search.
* In-memory documents are temporary and may not be available if Vercel routes requests to another function instance or restarts one.
* After finding the similar context based on the user's question.
* Send the context and query to the LLM model, which is from chatOpenRouter.
* It will return user interactive response using those chunks.
* Connected the fastapi endpoints.
* Used streamlit for web based interaction.
* Deployed using the render host.

## What I learned
* I have built this model from scratch.
* Learned how to use Rag syntax in real model.
* Learned how to use fast api upload files and chat endpoints.
* Learned the how to use streamlit while building.
* Learned how to connect streamlit with fast api endpoints.
* Learned why time optimization is important and how to make computation faster.



