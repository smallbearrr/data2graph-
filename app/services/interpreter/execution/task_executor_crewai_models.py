"""CrewAI execution data models."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field


class CrewAICodeTaskPayload(BaseModel):
    """Payload for CrewAI code execution task result."""
    
    status: str = Field(default="failed")
    summary: str = Field(default="")
    methods: str = Field(default="")
    artifacts: List[str] = Field(default_factory=list)
    key_results: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    error: str = Field(default="")


class CrewAIArtifactSyncResult(BaseModel):
    """Result of CrewAI artifact synchronization."""
    
    persisted_artifacts: List[str] = Field(default_factory=list)
    synced_artifacts: List[str] = Field(default_factory=list)
    missing_artifacts: List[str] = Field(default_factory=list)


class FigurePlanPayload(BaseModel):
    """One planned figure inside a visualization node figure pack."""

    title: str = Field(default="")
    plot_family: str = Field(default="comparison")
    visualization_role: str = Field(default="")
    visual_goal: str = Field(default="")
    complex_visual_type: Optional[str] = Field(default=None)
    complex_visual_required: Optional[bool] = Field(default=None)
    complex_visual_rationale: Optional[str] = Field(default=None)
    artifact_name: str = Field(default="")
    implementation_notes: List[str] = Field(default_factory=list)
    artifact_requirements: List[str] = Field(default_factory=list)
    quality_checks: List[str] = Field(default_factory=list)


class VisualizationPlanPayload(BaseModel):
    """Structured visualization plan produced by the planner agent."""

    plot_family: str = Field(default="comparison")
    visual_goal: str = Field(default="")
    visualization_role: str = Field(default="")
    figure_budget: int = Field(default=1)
    complex_visual_type: Optional[str] = Field(default=None)
    complex_visual_required: Optional[bool] = Field(default=None)
    complex_visual_rationale: Optional[str] = Field(default=None)
    figure_plans: List[FigurePlanPayload] = Field(default_factory=list)
    implementation_notes: List[str] = Field(default_factory=list)
    artifact_requirements: List[str] = Field(default_factory=list)
    quality_checks: List[str] = Field(default_factory=list)


class VisualizationCritiquePayload(BaseModel):
    """Critique result for visualization artifacts."""

    summary: str = Field(default="")
    retry_recommended: bool = Field(default=False)
    critic_issues: List[str] = Field(default_factory=list)
    revised_plot_spec: str = Field(default="")
    approved_artifacts: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
