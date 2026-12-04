from langchain_core.prompts import ChatPromptTemplate


rewrite_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            Given the conversation history and latest user question,
            rewrite the question so it can be understood without
            the conversation history.

            Only return the rewritten question.
            """
        ),
        (
            "human",
            """
            Chat History:
            {history}

            Question:
            {question}
            """
        )
    ]
)


def rewrite_question(llm, question, history):

    chain = rewrite_prompt | llm

    response = chain.invoke(
        {
            "history": history,
            "question": question
        }
    )

    content = response.content
    if isinstance(content, str):
        return content.strip() or question
    if isinstance(content, list):
        # Gemini can return text as a list of content blocks.
        text = "".join(
            block if isinstance(block, str) else block.get("text", "")
            for block in content
            if isinstance(block, str) or isinstance(block, dict)
        ).strip()
        return text or question
    return str(content).strip() or question
