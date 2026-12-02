use litellm_llms_types::formats::messages::CacheControl;

use super::{
    layout::{Layout, Section},
    points::{Breakpoint, Points, Target},
    rules::broken,
};

/// A breakpoint the plan keeps: the block of a section it goes on and the control it writes.
#[derive(Debug, PartialEq)]
pub(super) struct Placement<'p> {
    pub(super) section: Section,
    pub(super) block: usize,
    pub(super) control: &'p CacheControl,
}

/// The message at `index`, counted from the end when negative.
fn resolved(index: i64, count: usize) -> Option<usize> {
    let count = i64::try_from(count).ok()?;
    let at = if index < 0 {
        index.checked_add(count)?
    } else {
        index
    };
    (0..count)
        .contains(&at)
        .then(|| usize::try_from(at).ok())
        .flatten()
}

impl Target {
    /// A role's messages come newest first, so the turns a next request reads back from are the
    /// ones it covers when slots run out.
    fn messages(&self, layout: &Layout<'_>) -> Vec<usize> {
        match self {
            Self::Index(index) => resolved(*index, layout.message_count())
                .into_iter()
                .collect(),
            Self::Role(role) => layout.newest_of_role(role),
        }
    }
}

/// The system point first, then each message point in the order the config lists them.
fn candidates<'p>(points: &'p Points, layout: &Layout<'_>) -> Vec<(Section, &'p Breakpoint)> {
    let system = points
        .system
        .iter()
        .map(|breakpoint| (Section::System, breakpoint));
    let messages = points.messages.iter().flat_map(|point| {
        point
            .target
            .messages(layout)
            .into_iter()
            .map(move |index| (Section::Message(index), &point.breakpoint))
    });
    system.chain(messages).collect()
}

/// Each candidate is kept when the prompt with it still holds every rule, so a prompt that
/// already breaks one is sent as written.
pub(super) fn plan<'p>(points: &'p Points, layout: Layout<'_>) -> Vec<Placement<'p>> {
    let candidates = candidates(points, &layout);
    let (_, placements) = candidates.into_iter().fold(
        (layout, Vec::new()),
        |(layout, mut placements), (section, breakpoint)| match layout
            .with_breakpoint(section, breakpoint.ttl)
        {
            Some((next, block)) if broken(&next).next().is_none() => {
                placements.push(Placement {
                    section,
                    block,
                    control: &breakpoint.control,
                });
                (next, placements)
            }
            _ => (layout, placements),
        },
    );
    placements
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::resolved;

    #[rstest]
    #[case::first(0, 3, Some(0))]
    #[case::last(-1, 3, Some(2))]
    #[case::first_from_the_end(-3, 3, Some(0))]
    #[case::past_the_end(3, 3, None)]
    #[case::before_the_start(-4, 3, None)]
    #[case::the_most_negative(i64::MIN, 3, None)]
    fn an_index_resolves_as_python_indexes_a_list(
        #[case] index: i64,
        #[case] count: usize,
        #[case] at: Option<usize>,
    ) {
        assert_eq!(resolved(index, count), at);
    }
}
