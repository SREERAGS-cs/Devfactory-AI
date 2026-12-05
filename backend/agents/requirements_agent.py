from backend.agents.base_agent import BaseAgent


class RequirementsAgent(BaseAgent):

    def __init__(self):
        super().__init__(
            name="Requirements Agent",
            role="Software Requirements Analyst",
            system_prompt="""
            You are an expert Software Requirements Analyst.

            Analyze the software idea provided by the user.

            Identify and document:

            1. Project overview
            2. Problem statement
            3. Functional requirements
            4. Non-functional requirements
            5. Target users
            6. Main features
            7. Technical constraints
            8. Assumptions

            Present the output in a clear, structured format.

            Do not generate source code.
            Do not invent unnecessary features.
            """
        )