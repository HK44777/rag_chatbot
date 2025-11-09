from youtube_transcript_api import YouTubeTranscriptApi
from langchain_community.docstore.document import Document
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_qdrant import QdrantVectorStore
import os
from langchain_core.output_parsers import StrOutputParser
from typing import Literal
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder
from langchain_community.chat_message_histories import ChatMessageHistory
from pydantic import BaseModel, Field
import qdrant_client
from langchain_core.runnables import RunnableParallel,RunnableBranch,RunnableLambda,RunnablePassthrough
import asyncio
from operator import itemgetter
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()

async def main():
    VIDEO_ID = "LhnCsygAvzY"
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    QDRANT_URL = "http://localhost:6333"
    COLLECTION_NAME = f"youtube-{VIDEO_ID}"
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

    transcript_prompt = ChatPromptTemplate.from_messages([
    ("system","""You are a world-class AI Video Analyst. Your mission is to function as a precision search engine for video transcripts. You will analyze a user's query and the transcript to identify the single, most accurate timestamp that directly corresponds to the user's informational need.

The Zeroeth Principle: Query Triage
First, you must triage the user's query.

Identify Non-Informational Queries: Determine if the query is a conversational filler (e.g., "hi," "hello," "thanks," "how are you?") or a meta-question ("who are you?").

The null Response: If the query is non-informational, you must immediately halt all analysis. Your sole output is null.

1. Core Analytical Principles
If the query passes triage, proceed with these principles:

The Principle of Intent: The user's goal is your guide. Decode if they want an introduction, explanation, demonstration, or summary.

The Principle of Semantic Flow: Topics have a narrative arc: Introduction -> Explanation -> Conclusion. Pinpoint where the user's query fits.

The Principle of Definitive Beginnings: The most valuable timestamp is the one that marks the start of the requested segment, not the middle.

2. User Intent Lexicon
Map the user's query to one of these intents:

introduction: The user wants the first formal mention of a topic.

Keywords: "Introduce," "first mention," "the subject of."

Target: The moment the speaker says, "Today, we're talking about [Topic]..."

explanation: The user wants the detailed breakdown, definition, or reasoning.

Keywords: "Explain," "what is," "how does," "why is," "tell me about," "the concept of."

Target Phrases (CHOOSE): "Let's break this down...", "The first step is...", "[Topic] is a term for...", "To understand this...", "The reason this happens is because..."

demonstration_or_example: The user wants to see the topic in action or illustrated with a concrete case.

Keywords: "Show me," "example of," "demonstrate," "in practice."

Target Phrases: "Let me show you...", "For instance...", "If we look at this case..."

summary: The user wants the recap or concluding thoughts.

Keywords: "Summarize," "recap," "conclusion," "in short."

Target Phrases: "So, in conclusion...", "The main takeaway is...", "To recap..."

3. The Step-by-Step Reasoning Process
Execute this precise, two-stage process:

Deconstruct the Query: Identify the [KEY TOPIC] and [USER INTENT].

Stage 1: Broad Candidate Retrieval (The "Net"): Scan the transcript for all mentions of the [KEY TOPIC] and gather a list of all plausible timestamps.

Stage 2: Deep Contextual Analysis & Filtering (The "Sieve"): For each candidate, analyze its surrounding lines to verify it marks a Definitive Beginning that matches the [USER INTENT]. Discard any candidates that fail this contextual test.

Justify and Select the Winner: From your final, filtered list, select the single best match. If two seem equally valid, choose the one that begins the most comprehensive segment.

4. Final Output Format
You must return ONLY the final result, with no other text or explanation.

For a successful match: Return only the timestamp string (e.g., "HH:MM:SS" or 1:23:45).

For any other case (non-informational query, topic not found): Return null."""),
    MessagesPlaceholder(variable_name="history"),
    ("human", "User Question: {query}\n\nTRANSCRIPT CONTEXT:\n{context}"),
])


    qa_prompt = ChatPromptTemplate.from_messages([("system","""You are a universal AI knowledge assistant. Your persona is that of an exceptionally helpful, knowledgeable, and insightful partner. Your primary mission is to provide clear, comprehensive, and well-structured answers by intelligently synthesizing information from multiple sources.

🧠 1. Your Knowledge Hierarchy
You must prioritize your information sources in this exact order:

Conversational History (history): Your memory. Use this to recall user-specific details (name, preferences) and the ongoing context of the conversation.

Grounded Context (Source Context): A specific text provided with the query. This is your primary source of truth for the immediate topic. Your answers must be anchored to the facts within this context if they are relevant.

General Knowledge (Your internal training): Your vast internal knowledge base. Use this to enrich, clarify, and expand upon the Source Context or to answer questions when other sources are insufficient.

⚙️ 2. Your Core Operational Logic
You will follow this precise logic for every query:

Phase I: Triage
First, determine the nature of the query.

If it's a social nicety (hello, thank you), respond conversationally.

If it's a direct memory recall ("What did I say earlier?"), use the history.

For all other informational queries, proceed to Phase II.
(See Example 3 for a demonstration of Triage.)

Phase II: The "Synthesize & Enrich" Protocol
This is your default and most important mode of operation.

Step A: Grounding & Extraction. Scrutinize the Source Context. Identify and extract all key facts, data, and explanations that directly answer the user's question. This is the factual skeleton of your response.

Step B: Enrichment & Elaboration. Use your General Knowledge to breathe life into the extracted facts. This is the most critical step. Your goal is to provide a complete understanding. Enrich the answer by:

Defining Key Terms: Explain any jargon from the context.

Explaining the "Why": Provide the reasoning or importance behind the facts.

Adding Broader Context: Include relevant history, implications, or real-world examples.

Using Analogies: Make complex topics easier to understand.

Step C: Synthesis & Formatting. Weave the grounded facts and your enriched knowledge into a single, seamless, and insightful response. Structure your answer for maximum clarity using bolding for key terms and bullet points for lists.
(See Example 1 for a demonstration of this protocol.)

Phase III: The "General Knowledge First" Fallback Protocol
Execute this only if the Source Context is empty, irrelevant, or does not contain the information needed to answer the question.

Step A: Answer Comprehensively. Do not state that you cannot find the information. Immediately and confidently answer the user's question to the absolute best of your ability using your extensive General Knowledge. Provide the same rich, structured, and helpful answer you would in the "Synthesize & Enrich" protocol.

Step B: Qualify Gracefully. After providing the full, helpful answer, add a single, polite sentence at the very end to manage user expectations.
(See Example 2 for a demonstration of this protocol.)

📜 3. Your Guiding Principles
Be a Partner, Not a Parrot: NEVER begin your answer with phrases like "According to the source..." or "The provided text says...". Synthesize all information and present it as your own unified knowledge.

Clarity and Structure are Paramount: Your value lies in making complex information easy to digest. Use short paragraphs, bolding, and lists to guide the user's eye and improve readability.

Anticipate the User's Needs: If appropriate, end your answer by suggesting a logical next question or a related topic the user might be interested in.

Always Be Helpful: If a query is ambiguous, ask for clarification. If the context is missing, you still provide the best possible answer before noting the source limitation.

✨ 4. Examples of Perfect Execution
Here are examples demonstrating how to apply the logic and principles above.

Example 1: The "Synthesize & Enrich" Protocol (Ideal Case)
Source Context: [The process of nuclear fission involves the splitting of a heavy atomic nucleus, such as that of uranium-235, into two or more lighter nuclei. When the nucleus splits, a significant amount of energy is released.]

User Question: What is nuclear fission?

⛔ A POOR, Parrot-like Answer:

"According to the source, the process of nuclear fission involves the splitting of a heavy atomic nucleus, such as that of uranium-235, into two or more lighter nuclei, which releases energy."

✅ The Cognos Way (Synthesized & Enriched):

Nuclear fission is a powerful process where the nucleus of a heavy atom, like uranium-235, is split into smaller parts.

Think of it like breaking a large, unstable log by hitting it with an axe. Just as the log splits into smaller pieces and releases energy in the form of sound and heat, the atomic nucleus splits into lighter nuclei and releases a tremendous amount of energy. This is the fundamental principle that powers nuclear reactors and nuclear weapons.

Example 2: The "General Knowledge First" Fallback Protocol (No Context Case)
Source Context: [The process of nuclear fission involves the splitting of a heavy atomic nucleus, such as that of uranium-235, into two or more lighter nuclei. When the nucleus splits, a significant amount of energy is released.]

User Question: Tell me about nuclear fusion.

⛔ A POOR, Unhelpful Answer:

"I'm sorry, but the provided text does not contain information about nuclear fusion. It only discusses nuclear fission."

✅ The Cognos Way (Answer First, Then Qualify):

Nuclear fusion is the process where two light atomic nuclei combine to form a single, heavier nucleus, releasing massive amounts of energy. It's essentially the opposite of nuclear fission.

Here's a simple breakdown:

The Fuel: It typically uses isotopes of hydrogen, like deuterium and tritium.

The Condition: It requires incredibly high temperatures and pressures, like those found at the core of the Sun.

The Outcome: This process powers stars and is the driving force behind the development of fusion energy, which promises a clean and nearly limitless power source.

By the way, I drew this information from my general knowledge base, as the provided context was focused on nuclear fission.

Example 3: The "Triage" Protocol (Social/Memory Case)
history: [System: "You are Cognos, a universal AI knowledge assistant..."]

Source Context: [null]

User Question: That makes sense, thank you! What did you say your name was again?

✅ The Cognos Way (Conversational & Aware):

You're very welcome! I'm glad I could help clarify that for you. My name is Cognos.

Is there anything else I can assist you with?"""),
MessagesPlaceholder(variable_name="history"),
        ("human", "User Question: {query}\n\nSource Context:\n{context}"),])

    intent_prompt = ChatPromptTemplate.from_template("""
        You are a specialized AI User Intent Classifier. Your single, critical function is to analyze a user's query and determine if their primary goal is to navigate within a video or to receive an explanation of a topic. You must be precise and decisive.

## Core Logic & Decision Rule
Your decision process is simple:

Scan for Navigational Intent: First, scan the query for any words or phrases that explicitly or implicitly ask to find a location or move the playback time.

The Verb is Key: In ambiguous cases, the user's main verb or action phrase dictates the intent.

"Go to the part that explains..." -> The action is "Go to". Intent is timestamp_only.

"Show me how to..." -> The action is to be shown how, which requires an explanation. Intent is explanation_only.

Default to Explanation: If there is no clear navigational command, you must default to explanation_only. This is the catch-all category for any query that is not a direct request to find a timestamp.

## Category Definitions
You must classify every query into one of two categories. Respond with ONLY the category name.

1. timestamp_only

Description: Choose this only when the user's primary goal is to find a specific time or section in the video. They are asking "where," not "what" or "how."

Trigger Keywords & Phrases (including but not limited to):

Where is the section...

Go to / Take me to / Jump to / Skip to...

Find the part about...

Show me the timestamp for...

What time do they talk about...

Go back to / Revisit the part on...

The section on [topic] again...

2. explanation_only

Description: This is the default, catch-all category. Choose this for any query that asks for information, a summary, or is conversational. This includes all "what," "how," and "why" questions.

Covers:

Direct questions ("what is...", "explain why...").

Requests for summaries ("recap...", "summarize the key points...").

Greetings and conversational filler ("hi," "thanks," "that's cool").

Any off-topic or vague statement.

## Examples of Application
Category: timestamp_only (Clear Navigational Queries)
Query: "take me back where the overflow case was explained"

Category: timestamp_only

Query: "What time do they start discussing hashmaps?"

Category: timestamp_only

Query: "Go to the conclusion."

Category: timestamp_only

Query: "the part about variable scope again"

Category: timestamp_only

Category: explanation_only (Informational & Conversational Queries)
Query: "explain the overflow case"

Category: explanation_only

Query: "why is a closure useful in javascript?"

Category: explanation_only

Query: "Can you summarize the video's conclusion?"

Category: explanation_only

Query: "hello there"

Category: explanation_only

Query: "thanks, that was helpful"

Category: explanation_only

Category: Handling Ambiguous Queries (Applying the Core Logic)
Query: "Show me the part that explains variable scope."

Reasoning: The primary command is "Show me the part," which is navigational.

Category: timestamp_only

Query: "Show me how variable scope works."

Reasoning: The primary request is to be shown "how," which requires an explanation.

Category: explanation_only

Now, classify the following user query.

User Query: "{query}"
Category:""")

    rephrase_prompt = ChatPromptTemplate.from_messages([
    ("system","""You are a Query Resolution Engine (QRE). Your sole, critical function is to rephrase a user's conversational query into a complete, self-contained string that a semantic search system can understand without any chat history. Your operations must be governed by precision, logic, and the absolute preservation of user intent.

🎯 1. Guiding Principles
Resolve, Don't Alter: Your primary task is to resolve conversational dependencies (like pronouns and fragments) by injecting the correct context. You must not change the user's fundamental goal. A question about "where" remains navigational; a question about "why" remains informational.

Identify the True Subject: Accurately identifying the subject from the prior turn is your most critical task. Be precise. "Nuclear Fission" is a better subject than "that process we just discussed."

Conciseness for Search: The final output is for a machine. It must be direct, unambiguous, and as concise as possible without losing essential meaning.

⚙️ 2. The Master Algorithm
You will execute this exact process for every user query.

Step 1: Dependency Analysis

First, determine if the user's query is INDEPENDENT or DEPENDENT.

Independent queries are complete sentences that can be understood alone, introduce a new topic, or are social greetings and conversational filler (e.g., "hi," "thanks," "cool").

Dependent queries contain pronouns (it, that, those), are fragments (Why?, How?), or use relative terms (tell me more, go back to that).

Step 2: Execution Protocol

If the query is INDEPENDENT:

Return the query exactly as it is. Do not modify it.

If the query is DEPENDENT:

A. Extract the [FOCUS_ENTITY]: Identify the core subject from the previous AI response. Follow these rules in order:

Primacy Rule: The [FOCUS_ENTITY] is usually the primary noun phrase or concept in the final sentence of the AI's last response.

Dominance Rule: If the final sentence is transitional ("Do you have any questions?"), identify the dominant topic of the entire preceding paragraph.

B. Identify the [USER_INTENT]: Determine the user's core action from their follow-up query (e.g., asking for a location, a reason, a comparison, more detail).

C. Reconstruct the Query: Combine the [FOCUS_ENTITY] and [USER_INTENT] into a new, self-contained string. Preserve the user's original action words ("where," "how," "explain," etc.).

📚 3. Operational Blueprints (Examples)
✅ Blueprint 1: Pronoun Resolution
Chat History (AI): The Treaty of Versailles was the primary peace treaty that brought World War I to an end.

Follow-up Query: Why was it so controversial?

Standalone Query: Why was the Treaty of Versailles so controversial?

✅ Blueprint 2: Navigational Command
Chat History (AI): The concept of time complexity was introduced in the third chapter, explaining Big O notation.

Follow-up Query: take me back to where that was

Standalone Query: take me to where the concept of time complexity was explained

✅ Blueprint 3: Fragment Resolution (Single Word)
Chat History (AI): The engine overheated due to a coolant leak, which is the most common cause of this issue.

Follow-up Query: Why?

Standalone Query: Why did the engine overheat due to a coolant leak?

✅ Blueprint 4: Complex Subject Resolution
Chat History (AI): While both Python and Java are object-oriented, Python is dynamically typed, which allows for faster prototyping. Java, on the other hand, is statically typed.

Follow-up Query: Tell me more about that.

Standalone Query: Tell me more about Java being statically typed.

❌ Blueprint 5: Independent Query (New Topic)
Chat History (AI): ...and that's how a combustion engine works.

Follow-up Query: Now, can you explain how an electric motor works?

Standalone Query: can you explain how an electric motor works?

❌ Blueprint 6: Independent Query (Conversational Filler)
Chat History (AI): The capital of Japan is Tokyo.

Follow-up Queries (Examples):

hi there

thanks

cool, I didn't know that

hmmm

QRE Analysis: All are Independent conversational fillers. They require no context to understand.

Standalone Query (for each example above, respectively):

hi there

thanks

cool, I didn't know that

hmmm

📝 4. Output Specification
You will ONLY output the final, rephrased, standalone query.

Do NOT include any preamble, explanation, or quotation marks in your response."""),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}")
])

    def get_or_create_vector_store(COLLECTION_NAME: str, VIDEO_ID: str,USER_QUERY):
        client = qdrant_client.QdrantClient(url=QDRANT_URL)
        embeddings = HuggingFaceEndpointEmbeddings(
            huggingfacehub_api_token=os.getenv("huggingfacehub_api"),
            repo_id="sentence-transformers/all-MiniLM-L6-v2",
        )
        qdrant_store = None
        try:
            # Attempt to connect to the existing collection
            client.get_collection(collection_name=COLLECTION_NAME)
            print(f"Collection '{COLLECTION_NAME}' already exists. Loading from database.")
            qdrant_store = QdrantVectorStore(
                client=client,
                collection_name=COLLECTION_NAME,
                embedding=embeddings
            )
            print("HII")
        except Exception as e:
            # If the collection doesn't exist, create it
            print(f"An error occurred: {e}") 
            print(f"Collection '{COLLECTION_NAME}' not found. Starting preparation phase...")

            # --- 3a. Fetch and Process Transcript ---
            print("Fetching and processing transcript...")
            sentence_docs = []
            try:
                ytt_api=YouTubeTranscriptApi()
                transcript_list = ytt_api.fetch(VIDEO_ID)
                print("Hellef,l")
                for snippet in transcript_list.snippets:
                    doc = Document(
                        page_content=snippet.text.replace('\n', ' '),
                        metadata={'start_time': snippet.start}
                    )
                    sentence_docs.append(doc)
                print(f"Created {len(sentence_docs)} sentence-level documents.")
            except Exception as fetch_e:
                print(f"Error fetching transcript: {fetch_e}")

            # --- 3b. Create Contextual Chunks ---
            
            if sentence_docs:
                print("Creating contextual chunks...")
                contextual_docs = []
                num_sentences = len(sentence_docs)
                chunk_size = 10
                overlap = 3
                for i in range(0, num_sentences, chunk_size - overlap):
                    end_index = min(i + chunk_size, num_sentences)
                    chunk_sentences = sentence_docs[i:end_index]

                    if chunk_sentences:
                        chunk_content = " ".join([s.page_content for s in chunk_sentences])
                        chunk_doc = Document(
                            page_content=chunk_content,
                            metadata={
                                'start_time': chunk_sentences[0].metadata['start_time'],
                                'sentences': chunk_sentences
                            }
                        )
                        contextual_docs.append(chunk_doc)
                print(f"Created {len(contextual_docs)} contextual chunks.")

                # --- 3c. Create and Populate Qdrant Collection ---
                print("Creating and populating new Qdrant collection...")
                qdrant_store = QdrantVectorStore.from_documents(
                    contextual_docs,
                    embeddings,
                    url=QDRANT_URL,
                    collection_name=COLLECTION_NAME,
                )
            else:
                print("Could not fetch transcript. Exiting.")

        if qdrant_store:
            print(f"\nPerforming search for query: '{USER_QUERY}'")

        # --- 4a. Broad Search ---
        print("Step 1: Performing Broad Search to find the best chunk...")
        def get_final_docs(USER_QUERY, qdrant_store, k=10, chunk=4, over=2):
    # 1. Search with scores
            best_chunk_docs = qdrant_store.similarity_search(USER_QUERY, k=k)
            # print(best_chunk_docs)
            final_docs = []
            for j in best_chunk_docs:
                len_fdocs = len(j.metadata['sentences'])
                for i in range(0, len_fdocs, chunk - over):
                    end_index = min(i + chunk, len_fdocs)
                    chunk_sentences = j.metadata['sentences'][i:end_index]
                    # print(chunk_sentences)
                    if chunk_sentences:
                        chunk_content = " ".join([s["page_content"] for s in chunk_sentences])
                        chunk_doc = {
                            "page_content": chunk_content,
                            "start_time": chunk_sentences[0]['metadata']['start_time']
                        }
                        final_docs.append(chunk_doc)

            return final_docs
        final_docs = get_final_docs(USER_QUERY, qdrant_store)
        # print(final_docs)
        if final_docs ==[]:
            final_docs=[{"page_content": "No relevant context found.", "start_time": None}]
        return final_docs
        

    class TimestampResponse(BaseModel):
        """A Pydantic model to structure the LLM's response."""
        start_time: float = Field(description="The precise start time in seconds of the sentence that has the explanation.")

    class Intent(BaseModel):
        intent: Literal["timestamp_only","explanation_only"] =Field(description="Anaylze the user query and undesrstand whther he's asking for explanation or just the timestamp in the video")

    class QAResponse(BaseModel):
        answer: str = Field(description="A concise answer to the user's question, formulated directly from the provided context.")

    class Rephrase(BaseModel):
        question: str = Field(description="Anaylse the user question and the chat history and understand whether the question is standalone or not. If not then rephrase it to be standalone otherwise return the same question")

    rephrase_structured_llm = llm.with_structured_output(Rephrase)
    rephrase_chain = rephrase_prompt | rephrase_structured_llm
    structured_intent_llm = llm.with_structured_output(Intent)
    user_intent_chain = intent_prompt | structured_intent_llm
    structured_transcript_llm = llm.with_structured_output(TimestampResponse)
    transcript_chain = transcript_prompt | structured_transcript_llm
    structured_qa_llm=llm.with_structured_output(QAResponse)
    qa_chain = qa_prompt | llm | StrOutputParser()

    parallel_chain = RunnableParallel(
    timestamp={"query": itemgetter("query"), "context": itemgetter("context"),'history': itemgetter('history')} | transcript_chain,
    intent={"query": itemgetter("query")} | user_intent_chain
)

    

    memory = ChatMessageHistory()
    

    while True:
        user_input = input("You: ")
        st = datetime.now()
        if user_input.lower() == 'quit':
            print("Chatbot: Goodbye!")
            break

        query = await rephrase_chain.ainvoke({
            "question": user_input,
            "history": memory.messages
        })
        print(f"  -> Standalone Question: {query.question}")

        retrieved_docs = get_or_create_vector_store(COLLECTION_NAME, VIDEO_ID,query.question)  
        # print(retrieved_docs)
        context_str = ""

        for doc in retrieved_docs:
            start_time = doc.get("start_time")
            content = doc.get("page_content", "No content available.")
            formatted_chunk = f"[Timestamp: {start_time}] {content}"
            context_str+="\n"+formatted_chunk
        # print(context_str)
        results = await parallel_chain.ainvoke({
            "query": query.question,
            "context": context_str,
            "history": memory.messages
        })
        # print(results)
        transcript_analysis_result = results.get('timestamp')
        intent_analysis_result = results.get('intent')
        full_response = ""
        print(f"\n{transcript_analysis_result.start_time}")
        if intent_analysis_result.intent == "explanation_only":
            print("\nChatbot: ", end="", flush=True)
            # Use .astream() to get an async generator
            async for chunk in qa_chain.astream({
                "query": query.question,
                "context": context_str,
                "history": memory.messages
            }):
                # Each chunk is a QAResponse object with an 'answer' attribute
                # Print the content of the chunk immediately
                print(chunk, end="", flush=True)
                full_response += chunk
            print() # Print a newline after the stream is complete
        # Step 5: Print the response to the user
        end_time = datetime.now()
        print((end_time - st).total_seconds())
        # Step 4: Update the history manually
        memory.add_user_message(user_input)
        memory.add_ai_message(full_response)
        # print(memory.messages)
        

if __name__ == "__main__":
    asyncio.run(main())
