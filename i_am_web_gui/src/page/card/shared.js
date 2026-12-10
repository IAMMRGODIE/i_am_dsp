  // The small helpers both pages need: the card bundle and the kit bundle each
  // get this file once, so a fix lands on both.

  /// Keeps a value inside its range.
  function clamp(value, low, high) {
    return Math.min(high, Math.max(low, value));
  }
