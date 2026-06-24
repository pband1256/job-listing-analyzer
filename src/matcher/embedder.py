'''
Resume embedding and vector store setup using ChromaDB
Loads a resume PDF, chunks it by section, and embeds into a ChromaDB collection for semantic matching
'''

import os
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from loguru import logger

# Conditional imports for embedding providers
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    HuggingFaceEmbeddings = None


CHROMA_COLLECTION_NAME = 'resume_chunks'


def get_embedding_model():
    # Initialize embedding model based on config, default: sentence-transformers
    provider = os.getenv('EMBEDDING_PROVIDER', 'sentence-transformers')
    model_name = os.getenv('EMBEDDING_MODEL', 'all-MiniLM-L6-v2')

    if provider == 'sentence-transformers':
        if HuggingFaceEmbeddings is None:
            raise ImportError('Install sentence-transformers: pip install sentence-transformers')
        logger.info(f'Using sentence-transformers model: {model_name}')
        return HuggingFaceEmbeddings(model_name=model_name)
    else:
        raise ValueError(f'Unsupported embedding provider: {provider}')


def load_resume(
    resume_path: str = 'data/resume.pdf',
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list:
    '''
    Load a resume PDF and split into semantic chunks
    args:
        resume_path:    path to the resume PDF file
        chunk_size:     target chunk size in characters
        chunk_overlap:  overlap between chunks for context continuity
    returns:
        list of LangChain Document objects (chunked resume text)
    '''
    path = Path(resume_path)
    if not path.exists():
        raise FileNotFoundError(f'Resume not found at {resume_path}')

    logger.info(f'Loading resume from {resume_path}')
    loader = PyPDFLoader(str(path))
    pages = loader.load()

    # Combine all pages into a single document for better chunking
    full_text = '\n\n'.join(page.page_content for page in pages)
    logger.info(f'Resume loaded: {len(full_text)} chars across {len(pages)} pages')

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=['\n\n', '\n', '. ', ' ', ''],
    )

    chunks = splitter.create_documents(
        texts=[full_text],
        metadatas=[{'source': str(path), 'type': 'resume'}],
    )

    logger.info(f'Resume split into {len(chunks)} chunks')
    return chunks


def build_vector_store(
    resume_path: str = 'data/resume.pdf',
    persist_dir: str = None,
    force_rebuild: bool = False,
) -> Chroma:
    '''
    Build or load a ChromaDB vector store from the resume
    args:
        resume_path:    path to the resume PDF
        persist_dir:    directory to persist the vector store
        force_rebuild:  force rebuilding even if store exists
    returns:
        ChromaDB vector store with embedded resume chunks
    '''
    if persist_dir is None:
        persist_dir = os.getenv('CHROMA_PERSIST_DIR', './data/chroma_db')

    embedding_model = get_embedding_model()

    # Check if store already exists and doesn't need to be rebuilt
    if not force_rebuild and Path(persist_dir).exists():
        logger.info(f'Loading existing vector store from {persist_dir}')
        try:
            store = Chroma(
                collection_name=CHROMA_COLLECTION_NAME,
                embedding_function=embedding_model,
                persist_directory=persist_dir,
            )
            # Verify store has documents
            if store._collection.count() > 0:
                logger.info(f'Loaded {store._collection.count()} existing chunks')
                return store
        except Exception as e:
            logger.warning(f'Failed to load existing store: {e}, rebuilding...')

    # Build new store
    chunks = load_resume(resume_path)

    logger.info(f'Building vector store with {len(chunks)} chunks in {persist_dir}')
    store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        collection_name=CHROMA_COLLECTION_NAME,
        persist_directory=persist_dir,
    )

    logger.info('Vector store built and persisted')
    return store


def query_resume(
    vectorstore: Chroma,
    query: str,
    k: int = 3,
) -> list[dict]:
    '''
    Query the resume vector store for chunks most similar to a query
    args:
        vectorstore:    ChromaDB vector store
        query:          search query
        k:              number of results to return
    returns:
        list of dicts w/ 'text', 'score', and 'metadata'
    '''
    results = vectorstore.similarity_search_with_score(query, k=k)

    return [
        {
            'text': doc.page_content,
            'score': float(score),
            'metadata': doc.metadata,
        }
        for doc, score in results
    ]
