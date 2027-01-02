use jagua_rs::geometry::DTransformation;
use jagua_rs::probs::spp::entities::SPSolution;

/// Trait for listeners that can receive solutions during the optimization process
pub trait SolutionListener {
    fn report(&mut self, report: ReportType, solution: &SPSolution);

    fn report_phase(&mut self, _phase: OptimizationPhase) {}

    /// Reports the layout from which a call to [`crate::optimizer::separator::Separator::separate`] starts.
    fn report_separation_start(&mut self, _start: &SPSolution) {}

    /// Reports the moves applied in one separation iteration, in order.
    /// Items are identified by their position in the `placed_items` of the starting layout.
    fn report_moves(&mut self, _moves: &[(usize, DTransformation)]) {}

    fn report_separation_progress(&mut self, _progress: SeparationProgress) {}

    fn report_separation_result(&mut self, _result: SeparationResult) {}

    fn report_compression_progress(&mut self, _shrink_step: f32) {}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimizationPhase {
    Exploration,
    Compression,
}

/// Progress within one call to [`crate::optimizer::separator::Separator::separate`].
/// Iteration zero describes the initial layout; later values describe completed iterations.
#[derive(Debug, Clone, Copy)]
pub struct SeparationProgress {
    pub strip_width: f32,
    pub density: f32,
    pub iteration: usize,
    pub min_loss: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct SeparationResult {
    pub success: bool,
    pub elapsed_seconds: f32,
    pub total_evals: usize,
    pub total_moves: usize,
    pub iterations: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReportType {
    /// Report contains a feasible solution reached by the exploration phase.
    ExplFeas,
    /// Report contains an infeasible solution reached by the exploration phase.
    ExplInfeas,
    /// Report contains an intermediate solution from the exploration phase that is closer to feasibility than the previous one.
    ExplImproving,
    /// Report contains a feasible solution from the comparison phase.
    CmprFeas,
    /// Report contains the final solution
    Final,
}

/// A dummy implementation of the `SolutionListener` trait that does nothing.
pub struct DummySolListener;

impl SolutionListener for DummySolListener {
    fn report(&mut self, _report: ReportType, _solution: &SPSolution) {
        // Do nothing
    }
}
