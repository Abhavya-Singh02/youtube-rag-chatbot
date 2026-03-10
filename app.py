import streamlit as st
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.llms.base import LLM
from groq import Groq


# -------------------------
# GROQ LLM Wrapper
# -------------------------
class GroqLLM(LLM):
    client: Groq
    model: str = "llama-3.1-8b-instant"

    def _call(self, prompt, stop=None):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content

    @property
    def _llm_type(self):
        return "groq"


# -------------------------
# RAG Evaluation Function
# -------------------------
def evaluate_rag(llm, question, answer, context):

    eval_prompt = f"""
You are evaluating a Retrieval Augmented Generation (RAG) system.

Question:
{question}

Answer:
{answer}

Context:
{context}

Score the following from 1 to 10:

1. Relevance (Does the answer match the question?)
2. Faithfulness (Is the answer grounded in the context?)
3. Context Usage (Does the answer use retrieved information?)

Return ONLY like this:

Relevance: X
Faithfulness: X
Context Usage: X
"""

    result = llm(eval_prompt)

    return result


# -------------------------
# Extract Video ID
# -------------------------
def extract_video_id(url):

    if "v=" in url:
        return url.split("v=")[1].split("&")[0]

    if "youtu.be/" in url:
        return url.split("youtu.be/")[1]

    return None


# -------------------------
# Get Transcript
# -------------------------
def get_transcript(video_id):
    try:
        api = YouTubeTranscriptApi()

        transcript = api.fetch(
            video_id,
            languages=["en", "en-IN", "hi"]
        )

        text = " ".join(chunk.text for chunk in transcript)

        return text

    except TranscriptsDisabled:
        st.error("Captions are disabled for this video.")
        return None

    except Exception as e:
        st.error(f"Transcript error: {e}")
        return None


# -------------------------
# Build Vector Index
# -------------------------
def build_index(text):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_text(text)

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_texts(chunks, embeddings)

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    return retriever, chunks


# -------------------------
# Streamlit UI
# -------------------------
st.title("🎥 YouTube RAG Chatbot")

groq_key = st.text_input("Enter Groq API Key", type="password")

video_url = st.text_input("Enter YouTube Video URL")

question = st.text_input("Ask a question about the video")


# -------------------------
# Process Video
# -------------------------
if st.button("Process Video"):

    video_id = extract_video_id(video_url)

    if not video_id:
        st.error("Invalid YouTube URL")
        st.stop()

    # Show video
    st.subheader("📺 Video")
    st.video(f"https://www.youtube.com/watch?v={video_id}")

    with st.spinner("Fetching transcript..."):
        text = get_transcript(video_id)

    if text is None:
        st.stop()

    retriever, chunks = build_index(text)

    st.session_state["retriever"] = retriever
    st.session_state["chunks"] = chunks

    st.success("Video processed successfully!")

    # INDEXING DISPLAY
    st.subheader("1️⃣ Indexing Stage")

    st.write("Transcript Length:", len(text))
    st.write("Number of Chunks:", len(chunks))

    st.write("Sample Chunk")
    st.code(chunks[0][:400])


# -------------------------
# Ask Question
# -------------------------
if question:

    retriever = st.session_state.get("retriever")

    if retriever is None:
        st.warning("Please process the video first.")
        st.stop()

    # RETRIEVAL
    retrieved_docs = retriever.get_relevant_documents(question)

    st.subheader("2️⃣ Retrieval Stage")

    for i, doc in enumerate(retrieved_docs):
        st.write(f"Chunk {i+1}")
        st.write(doc.page_content[:300])

    context = "\n\n".join([doc.page_content for doc in retrieved_docs])

    # AUGMENTATION
    prompt = f"""
You are an AI assistant that answers questions using a YouTube video transcript.

Instructions:
- Answer the question ONLY using the provided context.
- Do not use outside knowledge.
- If the answer is not in the context, say "I don't know based on the video transcript."
- Be concise but informative.
- When possible, explain clearly using the information from the context.
- whatever the video language always generate the output in english.

Context:
{context}

Question:
{question}

Answer:
"""

    st.subheader("3️⃣ Augmentation Stage")

    st.code(prompt[:800])

    # GENERATION
    client = Groq(api_key=groq_key)
    llm = GroqLLM(client=client)

    answer = llm(prompt)

    st.subheader("4️⃣ Generation Stage")

    st.success(answer)

    # EVALUATION
    evaluation = evaluate_rag(llm, question, answer, context)

    st.subheader("5️⃣ Evaluation")

    st.write(evaluation)