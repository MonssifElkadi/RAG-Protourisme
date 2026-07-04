from dotenv import load_dotenv

from langchain_community.document_loaders import DirectoryLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()

DOCS_PATH = "Docs"
DB_PATH = "chroma_db"

# 1. Load DOCX files
loader = DirectoryLoader(
    DOCS_PATH,
    glob="**/*.docx",
    loader_cls=Docx2txtLoader
)

documents = loader.load()

print(f"Loaded {len(documents)} documents")

# 2. Split documents into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150
)

chunks = splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks")

# 3. Create local HuggingFace embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4. Store chunks in Chroma vector DB
db = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=DB_PATH
)

print("Done. Chroma database created successfully.")