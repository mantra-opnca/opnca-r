//! Dependency graph and execution planner for pharmacokinetic metrics (spec §6.1, §11.6).

use opnca_policy::ExecutionPlan;
use opnca_types::MetricId;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::error::GraphError;
use crate::nodes::{direct_prerequisites_for_metric, primary_node_for_metric, OperatorNode};

/// The execution schedule produced by the planner for a given set of requested metrics.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionSchedule {
    pub metrics: Vec<MetricId>,
    pub required_nodes: BTreeSet<OperatorNode>,
    pub execution_order: Vec<OperatorNode>,
    pub skipped_nodes: BTreeSet<OperatorNode>,
}

/// Detailed explanation of an operator node's role in a planned execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeExplanation {
    pub node: OperatorNode,
    pub is_required: bool,
    pub required_by_metrics: Vec<MetricId>,
    pub prerequisites: Vec<OperatorNode>,
}

/// Structured explanation report for an execution plan.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GraphExplanation {
    pub schedule: ExecutionSchedule,
    pub node_explanations: Vec<NodeExplanation>,
    pub mermaid_diagram: String,
}

/// The metric dependency graph and execution planner.
#[derive(Debug, Default, Clone, Copy)]
pub struct MetricGraph;

impl MetricGraph {
    /// Create a new metric dependency graph.
    pub const fn new() -> Self {
        Self
    }

    /// Compute the transitive set of required operator nodes for a list of metrics.
    pub fn required_nodes(
        &self,
        metrics: &[MetricId],
    ) -> Result<BTreeSet<OperatorNode>, GraphError> {
        if metrics.is_empty() {
            return Ok(BTreeSet::new());
        }

        let mut required = BTreeSet::new();
        let mut queue = VecDeque::new();

        // Start by discovering direct nodes for every metric
        for &metric in metrics {
            let primary = primary_node_for_metric(metric)?;
            if required.insert(primary) {
                queue.push_back(primary);
            }
            for prereq in direct_prerequisites_for_metric(metric)? {
                if required.insert(prereq) {
                    queue.push_back(prereq);
                }
            }
        }

        // Always include PreparedBatch if anything is computed
        required.insert(OperatorNode::PreparedBatch);

        // Transitive expansion along DAG edges
        while let Some(node) = queue.pop_front() {
            for &prereq in node.direct_prerequisites() {
                if required.insert(prereq) {
                    queue.push_back(prereq);
                }
            }
        }

        Ok(required)
    }

    /// Compute the topological execution order for the required nodes of a metric set.
    pub fn topological_order(&self, metrics: &[MetricId]) -> Result<Vec<OperatorNode>, GraphError> {
        let required = self.required_nodes(metrics)?;
        if required.is_empty() {
            return Ok(Vec::new());
        }

        // In-degree tracking for Kahn's algorithm
        let mut in_degree: BTreeMap<OperatorNode, usize> = BTreeMap::new();
        let mut dependents: BTreeMap<OperatorNode, Vec<OperatorNode>> = BTreeMap::new();

        for &node in &required {
            in_degree.insert(node, 0);
            dependents.insert(node, Vec::new());
        }

        for &node in &required {
            for &prereq in node.direct_prerequisites() {
                if required.contains(&prereq) {
                    *in_degree.entry(node).or_insert(0) += 1;
                    dependents.entry(prereq).or_default().push(node);
                }
            }
        }

        let mut ready: VecDeque<OperatorNode> = in_degree
            .iter()
            .filter(|&(_, &deg)| deg == 0)
            .map(|(&node, _)| node)
            .collect();

        let mut order = Vec::with_capacity(required.len());

        while let Some(node) = ready.pop_front() {
            order.push(node);
            if let Some(deps) = dependents.get(&node) {
                for &dep in deps {
                    if let Some(deg) = in_degree.get_mut(&dep) {
                        *deg -= 1;
                        if *deg == 0 {
                            ready.push_back(dep);
                        }
                    }
                }
            }
        }

        if order.len() != required.len() {
            return Err(GraphError::CycleDetected(
                "cycle detected in metric dependency graph".into(),
            ));
        }

        Ok(order)
    }

    /// Check if a specific operator node is required for a metric list.
    pub fn is_required(&self, node: OperatorNode, metrics: &[MetricId]) -> bool {
        self.required_nodes(metrics)
            .map(|req| req.contains(&node))
            .unwrap_or(false)
    }

    /// Find all dependencies (transitive prerequisite nodes) of a single metric.
    pub fn dependencies_of(&self, metric: MetricId) -> Result<Vec<OperatorNode>, GraphError> {
        self.topological_order(&[metric])
    }

    /// Create an execution schedule for a full [`ExecutionPlan`].
    pub fn plan_execution(&self, plan: &ExecutionPlan) -> Result<ExecutionSchedule, GraphError> {
        let required_nodes = self.required_nodes(&plan.metrics)?;
        let execution_order = self.topological_order(&plan.metrics)?;
        let all_nodes: BTreeSet<OperatorNode> = OperatorNode::all().iter().copied().collect();
        let skipped_nodes = all_nodes.difference(&required_nodes).copied().collect();

        Ok(ExecutionSchedule {
            metrics: plan.metrics.clone(),
            required_nodes,
            execution_order,
            skipped_nodes,
        })
    }

    /// Generate a Mermaid flowchart string representing the execution plan and dependencies.
    pub fn to_mermaid(&self, metrics: &[MetricId]) -> String {
        let required = self.required_nodes(metrics).unwrap_or_default();
        let mut s = String::from("flowchart TD\n");
        s.push_str("    INPUT[\"BatchInput (time, conc, masks)\"] --> PREP[\"PreparedBatch\"]\n");

        for &node in OperatorNode::all() {
            if node == OperatorNode::PreparedBatch {
                continue;
            }
            let node_id = match node {
                OperatorNode::Extrema => "EXT",
                OperatorNode::Exposure => "EXP",
                OperatorNode::Terminal => "TERM",
                OperatorNode::Dose => "DOSE",
                OperatorNode::SteadyState => "SS",
                OperatorNode::Urine => "URINE",
                OperatorNode::DoseNormalized => "DN",
                OperatorNode::PreparedBatch => unreachable!(),
            };

            let style = if required.contains(&node) {
                "fill:#d1fae5,stroke:#059669,stroke-width:2px"
            } else {
                "fill:#f3f4f6,stroke:#9ca3af,stroke-dasharray: 5 5"
            };

            let label = format!("{node:?}");
            s.push_str(&format!("    {node_id}[\"{label}\"]\n"));
            s.push_str(&format!("    style {node_id} {style}\n"));

            for &prereq in node.direct_prerequisites() {
                let prereq_id = match prereq {
                    OperatorNode::PreparedBatch => "PREP",
                    OperatorNode::Extrema => "EXT",
                    OperatorNode::Exposure => "EXP",
                    OperatorNode::Terminal => "TERM",
                    OperatorNode::Dose => "DOSE",
                    OperatorNode::SteadyState => "SS",
                    OperatorNode::Urine => "URINE",
                    OperatorNode::DoseNormalized => "DN",
                };
                s.push_str(&format!("    {prereq_id} --> {node_id}\n"));
            }
        }

        s
    }

    /// Generate a Graphviz DOT representation of the graph.
    pub fn to_dot(&self, metrics: &[MetricId]) -> String {
        let required = self.required_nodes(metrics).unwrap_or_default();
        let mut s = String::from("digraph MetricGraph {\n    rankdir=LR;\n");
        s.push_str("    node [shape=box, fontname=\"Helvetica\"];\n");

        for &node in OperatorNode::all() {
            let label = format!("{node:?}");
            let color = if required.contains(&node) {
                "color=\"#059669\", style=filled, fillcolor=\"#d1fae5\""
            } else {
                "color=\"#9ca3af\", style=dashed, fillcolor=\"#f3f4f6\""
            };
            s.push_str(&format!("    \"{label}\" [{color}];\n"));
            for &prereq in node.direct_prerequisites() {
                let prereq_label = format!("{prereq:?}");
                s.push_str(&format!("    \"{prereq_label}\" -> \"{label}\";\n"));
            }
        }

        s.push_str("}\n");
        s
    }

    /// Generate an explainability report for an execution plan.
    pub fn explain(&self, plan: &ExecutionPlan) -> Result<GraphExplanation, GraphError> {
        let schedule = self.plan_execution(plan)?;
        let mermaid_diagram = self.to_mermaid(&plan.metrics);

        let mut node_explanations = Vec::new();
        for &node in OperatorNode::all() {
            let is_required = schedule.required_nodes.contains(&node);
            let mut required_by_metrics = Vec::new();
            for &metric in &plan.metrics {
                if let Ok(deps) = self.dependencies_of(metric) {
                    if deps.contains(&node) {
                        required_by_metrics.push(metric);
                    }
                }
            }
            node_explanations.push(NodeExplanation {
                node,
                is_required,
                required_by_metrics,
                prerequisites: node.direct_prerequisites().to_vec(),
            });
        }

        Ok(GraphExplanation {
            schedule,
            node_explanations,
            mermaid_diagram,
        })
    }
}
