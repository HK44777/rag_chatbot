import os
import asyncio # Import the asyncio library
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel
from pydantic import BaseModel, Field
from typing import Optional, Literal
from googleapiclient.discovery import build
from youtube_transcript_api import YouTubeTranscriptApi
from datetime import datetime
import time
from dotenv import load_dotenv
load_dotenv()
start_time = datetime.now()
# --- Configuration ---
# It's recommended to use environment variables for API keys for security.
# Replace "YOUR_..." with your actual API keys.
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
YOUTUBE_API_KEY = "AIzaSyBkjSrOyGG35Z0JXzr61xBc3D-O_W7U3aU"

# --- LLM Initialization ---
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")
video_id = "LhnCsygAvzY"

# --- Pydantic Models for Structured Output ---
# Renamed classes to follow PascalCase convention for better readability.
class TranscriptAnalysis(BaseModel):
    """Structured data extracted from a YouTube video transcript."""
    key_points: list[str] = Field(description="Analyse the given transcipt of youtube video and give overview of what is taught. Tell only what are taught not how they are taught. Let it be precise adn concise. Provide less points with concise information. Give content like telling whats done in video as the third person whos reviewing the video")
    tech_versions: Optional[list[str]] = Field(default=None, description="If the video is about a coding, provide the versions(e.g., 'Python 3.11', 'LangChain 0.1') of that technology that are discussed in the video only if provided in the available transcript. If not applicable or if not mentioned about the versions, return None")
    prerequisites: Optional[list[str]] = Field(default=None, description="If the video needs something to be known and done before wathcing or understadning the video then provide that in the list. If not applicable or if not mentioned about the prerequisites, return None")
    difficulty: Literal["Beginner","Intermediate","Advanced"] = Field(description="Analyse the transcript and provide the difficulty level of the video.")

class CommentAnalysis(BaseModel):
    """Structured summary synthesized from YouTube comments."""
    comment_summary : list[str] = Field(description="A list 3-5 synthesized insights for the viewer. Each point must be a direct statement about a critique, resource, or key question. Do NOT attribute the point to a 'commenter'. Frame it as a direct fact or observation. For example: 'The video has a potential error at 5:32 regarding...' or 'A key consideration for deployment is the ongoing operational cost for dynamic data.' IGNORE generic praise.")

# --- Define an async main function to run the logic ---
async def main():
    # --- Data Fetching ---
    # 1. Fetch Transcript
    print(f"Fetching transcript for video ID: {video_id}...")
    try:
        ytt_api=YouTubeTranscriptApi()
        transcript_list = ytt_api.fetch(video_id)
        full_transcript = " ".join([i.text for i in transcript_list.snippets])
        print("Transcript fetched successfully.")
    except Exception as e:
        print(f"Error fetching transcript: {e}")
        full_transcript = ""


    # 2. Fetch Comments
    print(f"Fetching comments for video ID: {video_id}...")
    try:
        youtube = build("youtube", "v3", developerKey=YOUTUBE_API_KEY)
        request = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=100,
            order="relevance"
        )
        response = request.execute()

        comments_list = []
        for item in response.get("items", []):
            comment_snippet = item["snippet"]["topLevelComment"]["snippet"]
            text = comment_snippet["textDisplay"]
            comments_list.append(text)

        full_comments = "\n".join(comments_list)
        print("Comments fetched successfully.")
    except Exception as e:
        print(f"Error fetching comments: {e}")
        full_comments = ""

    # --- Define Chains for Parallel Execution ---

    # 1. Transcript Analysis Chain
    transcript_prompt = ChatPromptTemplate.from_template(
        """
        You are a world-class Content Analyst and Strategist. Your mission is to deconstruct any video content—regardless of the subject—and present a clear, objective, and highly useful summary for a potential viewer.

    To achieve this, you MUST adhere to the following Core Analytical Principles:

    ### Principle 1: Assess Assumed Knowledge (for Difficulty & Prerequisites)
    Your primary task is to determine what the video creator ASSUMES the viewer already knows.
    - **Beginner:** Assumes little to no prior knowledge of the topic. Explains fundamental concepts from scratch.
    - **Intermediate:** Assumes the viewer understands the basics of the field. Builds upon foundational knowledge to explain more complex topics.
    - **Advanced:** Assumes the viewer is already an expert or professional. Dives into niche, complex, or theoretical details.
    Based on this assessment, you will INFER the logical `prerequisites` and determine the `difficulty`.

    ### Principle 2: Extract Verifiable Facts (for Key Topics & Resources)
    Your analysis of the video's content must be grounded in the transcript.
    - **Key Topics:** List the core arguments, steps, or concepts that are explicitly taught or demonstrated.
    - **Key Resources:** List any tangible people, places, tools, books, software, or other specific nouns mentioned as resources. If the content is purely conceptual, this can be null.

    **ANALYZE THE FOLLOWING CONTENT**

    **Video Transcript:**
    ---
    {transcript}
    ---

    Now, generate the complete, structured analysis based on the principles and data provided.
    """
    )
    structured_transcript_llm = llm.with_structured_output(TranscriptAnalysis)
    transcript_chain = transcript_prompt | structured_transcript_llm

    # 2. Comment Analysis Chain
    comment_prompt = ChatPromptTemplate.from_template(
        """
        You are a Community Feedback Analyst with a strict filter for value. Your goal is to find the "golden nuggets" in YouTube comments that provide real, actionable value to a viewer.

        **Instructions:**
        1.  **IGNORE** all generic praise ("great video!", "thanks!"), simple questions that are answered in the video, and spam.
        2.  **PRIORITIZE** comments that offer:
            - **Corrections or critical flaws** in the video's logic or code.
            - **Key unanswered questions** that reveal gaps in the explanation.
            - **Links to valuable external resources** (documentation, articles, tools).
            - **Alternative approaches or important considerations** not mentioned by the creator.
        3.  **SYNTHESIZE** multiple comments about the same topic into a single, concise point.
        4.  **REPHRASE** insights as direct, objective statements.
            - BAD: "A commenter asked how to deploy this."
            - GOOD: "A key consideration is how to handle real-world deployment and scaling."
            - BAD: "Someone shared a link..."
            - GOOD: "A helpful resource for advanced RAG techniques is available at [link]."
        5.  Limit your output to the **top 3-5 most important insights**. Quality over quantity.

        **User Comments:**
        ---
        {comments}
        ---

        Extract the most critical insights based on these strict instructions.
        """
    )
    structured_comment_llm = llm.with_structured_output(CommentAnalysis)
    comment_chain = comment_prompt | structured_comment_llm

    # --- Combine Chains for Parallel Execution ---
    parallel_chain = RunnableParallel(
        transcript_analysis=transcript_chain,
        comment_analysis=comment_chain
    )
    
    # --- ASYNC CHANGE: Use await and .ainvoke() instead of .invoke() ---
    print("\n--- Running chains in parallel... ---")
    results = await parallel_chain.ainvoke({
        "transcript": full_transcript,
        "comments": full_comments
    })

    # --- Display Cleaned Results ---
    # Extract the Pydantic model objects from the results dictionary
    transcript_analysis_result = results.get('transcript_analysis')
    comment_analysis_result = results.get('comment_analysis')
    
    print("\n--- Transcript Analysis ---")
    print(transcript_analysis_result)
    
    print("\n--- Comment Analysis ---")
    print(comment_analysis_result)

# --- ASYNC CHANGE: Standard way to run the main async function ---
if __name__ == "__main__":
    asyncio.run(main())
end_time = datetime.now()
print((end_time - start_time).total_seconds())