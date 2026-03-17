import os
from langchain_text_splitters import CharacterTextSplitter;
from langchain_text_splitters import RecursiveCharacterTextSplitter;
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI

from dotenv import load_dotenv

load_dotenv()

google_text= """
Google's initial public offering (IPO) took place on August 19, 2004. At IPO, the company offered 19,605,052 shares at a price of $85 per share.[68][69]  The sale of $1.67 billion gave Google a market capitalization of more than $23 billion.[72] 

Microsoft Corporation is an American multinational Microsoft Corporation corporation and technology conglomerate headquartered in Redmond, Washington.[2] Founded in 1975, the company became influential in the rise of personal computers through software like Windows, and the company has since expanded to Internet Logo used since 2012 services, cloud computing, video gaming and other fields. Microsoft is the largest software maker, one of the most valuable public U.S. companies,[a] and one of the most valuable brands globally.


Originally focused on GPUs for video gaming, Nvidia broadened their use into other markets, including artificial intelligence (AI), professional visualization, and supercomputing. The company's product lines include GeForce GPUs for gaming and creative workloads, and professional GPUs for edge Headquarters in Santa Clara, California, in 2023 computing, scientific research, and industrial applications. As of the first quarter of 2025, Nvidia Company Public held a 92% share of the discrete desktop and laptop type GPU market.[7][8] Traded as Nasdaq: NVDA 

Tesla's Q3 Results
Tesla reported record revenue of $25.2B in Q3 2024. The company exceeded analyst expectations by 15%. Revenue growth was driven by strong vehicle deliveries.

Model Y Performance  
The Model Y became the best-selling vehicle globally, with 350,000 units sold. Customer satisfaction ratings reached an all-time high of 96%. Model Y now represents 60% of Tesla's total vehicle sales.

Production Challenges
Supply chain issues caused a 12% increase in production costs. Tesla is working to diversify its supplier base. New manufacturing techniques are being implemented to reduce costs.

Breaking Bad:
Walter White celebrates his 50th birthday breakfast with his wife, Skyler, and their teenage son, Walter Jr., before heading off to his job as a high-school chemistry teacher. Frequent coughing fits result in Walt passing out at his second job at a car wash. Later, he is diagnosed with Stage 3 terminal lung cancer. Walt does a ride-along on a methamphetamine lab raid with his brother-in-law, DEA Agent Hank Schrader. DEA agents apprehend a cook/dealer named Emilio. Walt, waiting in the car, spots his former student Jesse Pinkman escaping the raid through a neighbor's window. Walt tracks down Jesse to propose a partnership wherein Walt cooks crystal meth and Jesse manages sales and distribution. They begin cooking crystal meth in a remote area of the desert in a recreational vehicle; Walt's skill in chemistry results in a pure, highly valuable product. Jesse approaches Krazy-8, a local distributor and cousin to Emilio, to arrange distribution. At a meetup with Walt, Emilio recognizes him from the DEA raid. A panicked Jesse tells Walt to run but knocks himself unconscious. Knowing the dealers intend to kill them both, Walt pretends to teach Emilio and Krazy-8 the crystal meth recipe before poisoning them with phosphine gas and driving off.
"""


def charTextSplit(txt):
    text_splitter = CharacterTextSplitter(
        chunk_size=100, 
        chunk_overlap=0,
        separator= " "
    )
    
    charSplitChunks = text_splitter.split_text(txt)
    
    for i, chunk in enumerate(charSplitChunks, 1):
        print(f"Chunk {i}: ({len(chunk)} chars)")
        print()
    
def recursiveTextSplit(txt):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=100, 
        chunk_overlap=0,
        separators=["\n\n", "\n", ". ", " ", ""],  # Multiple separators
    )

    recursiveSplitChunks = text_splitter.split_text(txt)
    
    for i, chunk in enumerate(recursiveSplitChunks, 1):
        print(f"Chunk {i}: ({len(chunk)} chars)")
        print(f'"{chunk}')
        print()
        
def semanticTextSplit(txt):
    
    text_splitter = SemanticChunker(
        embeddings=OpenAIEmbeddings(),
        breakpoint_threshold_type="percentile",
        breakpoint_threshold_amount=70
    )
    
    chunks = text_splitter.split_text(txt);
    
    for i, chunk in enumerate(chunks, 1):
        print(f"Chunk {i}: ({len(chunk)} chars)")
        print(f'"{chunk}')
        print()
        
def agenticChunking(txt):
    
    # Initialize the LLM
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)


    # Create the prompt
    prompt = f"""
        You are a text chunking expert. Split this text into logical chunks.

        Rules:
        - Each chunk should be around 200 characters or less
        - Split at natural topic boundaries
        - Keep related information together
        - Put "<<<SPLIT>>>" between chunks
        

        Text:
        {txt}

        Return the text with <<<SPLIT>>> markers where you want to split:
    """

    # Get AI response
    print("🤖 Asking AI to chunk the text...")
    response = llm.invoke(prompt)
    marked_text = response.content

    # Split the text at the markers
    chunks = marked_text.split("<<<SPLIT>>>")

    # Clean up the chunks (remove extra whitespace)
    clean_chunks = []
    for chunk in chunks:
        cleaned = chunk.strip()
        if cleaned:  # Only keep non-empty chunks
            clean_chunks.append(cleaned)

    # Show results
    print("\n🎯 AGENTIC CHUNKING RESULTS:")
    print("=" * 50)

    for i, chunk in enumerate(clean_chunks, 1):
        print(f"Chunk {i}: ({len(chunk)} chars)")
        print(f'"{chunk}"')
        print()
    
        
def main():
    print("in main method")
    
    # charTextSplit(google_text)
    # recursiveTextSplit(google_text)    
    # semanticTextSplit(google_text)
    agenticChunking(google_text)
    
    #1. TextSPlitter
    

if __name__ == "__main__":
    main()