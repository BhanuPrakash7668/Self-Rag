from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain import hub
from langchain_core.output_parsers import StrOutputParser

from dotenv import load_dotenv
from typing import List
from typing_extensions import TypedDict
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint, HuggingFacePipeline

from langgraph.graph import END, StateGraph, START

from prompts import DOCUMENT_GRADER_PROMPT, HALLUCINATION_GRADER_PROMPT, ANSWER_GRADER_PROMPT


KNOWLEDGE_BASE_URLS = [
    "https://devblogs.microsoft.com/cosmosdb/build-a-rag-application-with-langchain-and-local-llms-powered-by-ollama/?utm_source=chatgpt.com",
    "https://stackoverflow.blog/2023/10/18/retrieval-augmented-generation-keeping-llms-relevant-and-current/",
]


class GraphState(TypedDict):
    question: str
    generation: str
    documents: List[str]
    model: ChatOpenAI
    vector_store: Chroma
    hellucinated: bool
    valid_answer: bool 
    
    
class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""
    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'."
    )
    
class GradeHallucinations(BaseModel):
    """Binary score for hallucination present in generation answer."""

    binary_score: str = Field(
        description="Answer is grounded in the facts, 'yes' or 'no'"
    )


class GradeAnswer(BaseModel):
    """Binary score to assess answer addresses question."""
    binary_score: str = Field(
        description="Answer addresses the question, 'yes' or 'no'."
    )
    
    
def create_model(state):
    print("---- Creating model ----")
    '''
    llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    task="text-generation",
    )  

    state['model']  = ChatHuggingFace(llm=llm)
    '''
    state['model'] = ChatOpenAI(model="gpt-4.1-nano", temperature=0.0)
    return state


def build_vector_store(state):
    print("---- Building vector store ----")
    docs = [WebBaseLoader(url).load() for url in KNOWLEDGE_BASE_URLS]
    docs_list = [item for sublist in docs for item in sublist]
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=50)
    
    docs_split = text_splitter.split_documents(docs_list)
    
    vector_store = Chroma.from_documents(
        documents=docs_split,
        embedding=OpenAIEmbeddings(),
        collection_name="rag-chroma"
    )
    
    state['vector_store'] = vector_store
    
    return state


def get_relevant_documents(state):
    print("---- Getting relevant documents ----")
    question = state['question']
    vector_store = state['vector_store']
    documents = vector_store.similarity_search(question)
    state['documents'] = documents
    
    return state

def grade_documents(state):
    print("---- Grading documents ----")
    question = state['question']
    documents = state['documents']
    
    structured_llm_grader = state['model'].with_structured_output(GradeDocuments)
    grade_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", DOCUMENT_GRADER_PROMPT),
            ("human", "Retrieved Document: \n\n {documents}\n\n User Question: {question}"),
        ]
    )
    retrieval_grader = grade_prompt | structured_llm_grader
    
    filtered_docs = []
    
    for d in documents:
        score = retrieval_grader.invoke({"question": question, "documents": d.page_content})
        
        grade = score.binary_score.lower()
        
        if grade == "yes":
            print(f"-------{d}: DOCUMENT RELEVANT-------")
            filtered_docs.append(d)
        else:
            print(f"-------{d}: DOCUMENT NOT RELEVANT-------")
            continue
    state['documents'] = filtered_docs
    
    return state

def decide_to_generate(state):
    print("---- ACCESSING GRADED DOCUMENTS ----")
    
    filtered_documents = state['documents']
    if not filtered_documents:
        print("--Decision: ALL DOCUMENTS ARE NOT RELEVANT TO QUESTION, END----")
        return "end"
    else:
        print("--DESCISION GENERATE--")
        return "continue"
    
    
def generate_answer(state):
    print("---- Generating answer ----")
    question = state['question']
    documents = state['documents']
    prompt = hub.pull("rlm/rag-prompt")
    
    rag_chain = prompt | state['model'] | StrOutputParser()
    
    generation = rag_chain.invoke({"context": documents, "question": question})

    
    state['generation'] = generation
    
    return state 

def check_for_hallucination(state):
    print("---- Checking for hallucination ----")
    documents = state['documents']
    generation = state['generation']
    
    structured_llm_grader = state['model'].with_structured_output(GradeHallucinations)
    
    hellucination_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", HALLUCINATION_GRADER_PROMPT),
            ("human", "Set of facts: \n\n {documents} \n\n LLM Generation: {generation}"),
        ]
    ) 
    hellucination_grader = hellucination_prompt | structured_llm_grader 
    
    score = hellucination_grader.invoke({"documents": documents, "generation": generation})
    grade = score.binary_score.lower()
    
    if grade == "yes":
        print("---DECISION: [NO HALLUCINATIONS] GENERATION IS GROUNDED IN DOCUMENTS---")
        state['hallucinated'] = False
    else:
        print("---DECISION: [MODEL HALLUCINATED] GENERATION IS NOT GROUNDED IN DOCUMENTS")
        state['hallucinated'] = True
        
    return state

def grade_answer(state):
    print("---- Grading answer ----")
    
    question = state['question']
    generation = state['generation']
    
    structured_llm_grader = state['model'].with_structured_output(GradeAnswer)
    
    answer_prompt = ChatPromptTemplate.from_messages(
        [
            ("system", ANSWER_GRADER_PROMPT),
            ("human", "User Question: \n\n {question} \n\n LLM Generation: {generation}"),
        ]
    )
    answer_grader = answer_prompt | structured_llm_grader
    score = answer_grader.invoke({"question": question, "generation": generation})
    
    grade = score.binary_score.lower()
    
    if grade == "yes":
        print("---DECISION: GENERATION ADDRESSES QUESTION---")
        state['valid_answer'] = True
    else:
        print("---DECISION: GENERATION DOES NOT ADDRESS QUESTION")
        state['valid_answer'] = False
    
    return state


def build_graph():
    workflow = StateGraph(GraphState)
    
    workflow.add_node("create_model", create_model)
    workflow.add_node("build_vector_store", build_vector_store)
    workflow.add_node("get_relevant_documents", get_relevant_documents)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate_answer", generate_answer)
    workflow.add_node("check_for_hallucination", check_for_hallucination)
    workflow.add_node("grade_answer", grade_answer)

    workflow.add_edge(START, "create_model")
    workflow.add_edge("create_model", "build_vector_store")
    workflow.add_edge("build_vector_store", "get_relevant_documents")
    workflow.add_edge("get_relevant_documents", "grade_documents")
    
    workflow.add_conditional_edges("grade_documents",
                                   decide_to_generate,
                                   {
                                       "continue": "generate_answer",
                                       "end": END

                                   },
                                   )
    workflow.add_edge("generate_answer", "check_for_hallucination")
    workflow.add_edge("check_for_hallucination", "grade_answer")
    workflow.add_edge("grade_answer", END)
    
    
    return workflow.compile()

load_dotenv()
graph = build_graph()

response = graph.invoke({
    "question": "What are the main components of a RAG system, and which tools are mentioned for the orchestration layer?"
})

print("----Final Response---- ")

if 'hellucinated' in response.keys() and response['hallucinated']:
    print("MODEL HELLUCINATED, GENERATION IS NOT GROUNDED IN DOCUMENTS \n")
    
if 'valid_answer' in response.keys() and not response['valid_answer']:
    print("GENERATION DOES NOT ADDRESS QUESTION")

if 'generation'in response.keys():
    print("Generated Answer: \n")
    print(response['generation'])

