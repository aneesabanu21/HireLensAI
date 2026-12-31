"""Plotly figures for the results view."""

import plotly.graph_objects as go

from hirelens.enums import EvidenceClass
from hirelens.schemas import AssessmentResult
from hirelens.ui.view_models import evidence_counts

_EVIDENCE_COLORS = {
    EvidenceClass.DEMONSTRATED.label: "#1b7f4b",
    EvidenceClass.PARTIALLY_DEMONSTRATED.label: "#d4a017",
    EvidenceClass.UNCERTAIN.label: "#e07b00",
    EvidenceClass.LISTED_WITHOUT_EVIDENCE.label: "#9aa5b1",
    EvidenceClass.NOT_FOUND.label: "#b3261e",
}


def component_points_figure(result: AssessmentResult) -> go.Figure:
    """Points earned against the maximum each component can contribute."""
    comps = result.score_card.components
    names = [c.component.label for c in comps]
    max_points = [c.weight for c in comps]
    earned = [c.weighted_points for c in comps]
    fig = go.Figure()
    fig.add_bar(
        y=names,
        x=max_points,
        orientation="h",
        name="Maximum points",
        marker_color="#d9dee4",
        hovertemplate="%{y}: up to %{x:.0f} points<extra></extra>",
    )
    fig.add_bar(
        y=names,
        x=earned,
        orientation="h",
        name="Points earned",
        marker_color="#2f6fdd",
        text=[f"{e:.1f}" for e in earned],
        textposition="inside",
        hovertemplate="%{y}: %{x:.1f} points<extra></extra>",
    )
    fig.update_layout(
        barmode="overlay",
        height=340,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        yaxis={"autorange": "reversed"},
        xaxis={"title": "Points toward the total of 100"},
        legend={"orientation": "h", "y": -0.2},
    )
    return fig


def evidence_counts_figure(result: AssessmentResult) -> go.Figure:
    counts = evidence_counts(result.evidence_matches)
    labels = list(counts)
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=[counts[k] for k in labels],
            marker_color=[_EVIDENCE_COLORS[k] for k in labels],
            text=[counts[k] for k in labels],
            textposition="outside",
            hovertemplate="%{x}: %{y}<extra></extra>",
        )
    )
    fig.update_layout(
        height=300,
        margin={"l": 10, "r": 10, "t": 10, "b": 10},
        yaxis={"title": "Requirements", "dtick": 1},
        showlegend=False,
    )
    return fig