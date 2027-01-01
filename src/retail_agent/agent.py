"""Explicit, process-local registration and the τ-bench text adapter."""

from tau2.agent.base_agent import HalfDuplexAgent, ValidAgentInputMessage
from tau2.data_model.message import AssistantMessage, Message
from tau2.environment.tool import Tool
from tau2.registry import registry

from . import orchestrator
from .confirmation_d import ConfirmationClassifier
from .state import IntentHandling, WorkflowState

AGENT_NAME = "retail_resolution_agent"


class RetailAgent(HalfDuplexAgent[WorkflowState]):
    proposal_reply_classifier = False
    consent_verifier: orchestrator.ConsentVerifier | None = None
    confirmation_classifier: ConfirmationClassifier | None = None

    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        *,
        consent_verifier: orchestrator.ConsentVerifier | None = None,
        intent_handling: IntentHandling = "intent-legacy",
    ) -> None:
        super().__init__(tools=tools, domain_policy=domain_policy)
        self.intent_handling = intent_handling
        if consent_verifier is not None:
            self.consent_verifier = consent_verifier

    def get_init_state(
        self, message_history: list[Message] | None = None
    ) -> WorkflowState:
        return orchestrator.initialize(message_history)

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: WorkflowState
    ) -> tuple[AssistantMessage, WorkflowState]:
        return orchestrator.handle_message(
            message,
            state,
            policy=self.domain_policy,
            tools=self.tools,
            proposal_reply_classifier=self.proposal_reply_classifier,
            consent_verifier=self.consent_verifier,
            confirmation_classifier=self.confirmation_classifier,
            intent_handling=self.intent_handling,
        )


class ExperimentalConfirmationAgent(RetailAgent):
    """Configuration C, available only to explicit experiment callers."""

    proposal_reply_classifier = True


class ExperimentalJevConfirmationAgent(RetailAgent):
    """Configuration D, available only to explicit experiment callers."""

    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        *,
        classifier: ConfirmationClassifier,
        intent_handling: IntentHandling = "intent-legacy",
    ) -> None:
        super().__init__(
            tools=tools, domain_policy=domain_policy, intent_handling=intent_handling
        )
        self.confirmation_classifier = classifier


def create_agent(
    tools: list[Tool], domain_policy: str, **_unused: object
) -> RetailAgent:
    # The runner also supplies the full benchmark task. Only forward public inputs.
    return RetailAgent(tools=tools, domain_policy=domain_policy)


def register_agent() -> None:
    """Register once per process. Let τ-bench reject a conflicting factory."""
    if registry.get_agent_factory(AGENT_NAME) is not create_agent:
        registry.register_agent_factory(create_agent, AGENT_NAME)
