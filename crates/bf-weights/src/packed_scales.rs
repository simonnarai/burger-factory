//! Lossless 3-bit per-row E8M0 routed-expert scale packing.
//!
//! This is the byte-exact Rust counterpart of `omlx_mods`'s `packed_scales.py`.
//! Each row of `G` (`G % 8 == 0`) E8M0 bytes whose span is at most 7 packs into
//! `1 + 3*G/8` bytes: byte 0 is `row_base = min(row)`, followed by 3-bit offsets
//! `s - row_base` packed little-endian into 24-bit blocks.

use crate::{Result, WeightsError};

/// Number of packed bytes per row for `orig_cols` original scale columns.
pub fn packed_cols(orig_cols: usize) -> Result<usize> {
    if orig_cols == 0 || orig_cols % 8 != 0 {
        return Err(WeightsError::InvalidScaleShape(format!(
            "packed_scales requires orig_cols > 0 and a multiple of 8, got {orig_cols}"
        )));
    }
    let packed_body = orig_cols
        .checked_mul(3)
        .ok_or_else(|| {
            WeightsError::InvalidScaleShape(format!(
                "orig_cols overflow while computing packed size: {orig_cols}"
            ))
        })?
        / 8;
    Ok(1 + packed_body)
}

/// Pack `rows * orig_cols` E8M0 bytes into `rows * packed_cols(orig_cols)` bytes.
///
/// Rejects any row with `max - min > 7` via
/// [`WeightsError::ScaleSpanExceeded`].
pub fn pack_e8m0_rows(scales: &[u8], rows: usize, orig_cols: usize) -> Result<Vec<u8>> {
    let pcols = packed_cols(orig_cols)?;
    let expected = rows.checked_mul(orig_cols).ok_or_else(|| {
        WeightsError::ScaleBufferLength(format!(
            "rows * orig_cols overflow: {rows} * {orig_cols}"
        ))
    })?;
    if scales.len() != expected {
        return Err(WeightsError::ScaleBufferLength(format!(
            "expected {expected} bytes ({rows} rows x {orig_cols} cols), got {}",
            scales.len()
        )));
    }
    if rows == 0 {
        return Ok(Vec::new());
    }

    let out_len = rows.checked_mul(pcols).ok_or_else(|| {
        WeightsError::ScaleBufferLength(format!(
            "rows * packed_cols overflow: {rows} * {pcols}"
        ))
    })?;
    let mut out = vec![0u8; out_len];
    let blocks = orig_cols / 8;

    for row in 0..rows {
        let src = &scales[row * orig_cols..(row + 1) * orig_cols];
        let mut min = u8::MAX;
        let mut max = u8::MIN;
        for &value in src {
            min = min.min(value);
            max = max.max(value);
        }
        let span = (max - min) as usize;
        if span > 7 {
            return Err(WeightsError::ScaleSpanExceeded { row, span });
        }

        let dst = &mut out[row * pcols..(row + 1) * pcols];
        dst[0] = min;
        for block in 0..blocks {
            let base = block * 8;
            let o0 = src[base] - min;
            let o1 = src[base + 1] - min;
            let o2 = src[base + 2] - min;
            let o3 = src[base + 3] - min;
            let o4 = src[base + 4] - min;
            let o5 = src[base + 5] - min;
            let o6 = src[base + 6] - min;
            let o7 = src[base + 7] - min;

            let b0 = o0 | (o1 << 3) | ((o2 & 3) << 6);
            let b1 = (o2 >> 2) | (o3 << 1) | (o4 << 4) | ((o5 & 1) << 7);
            let b2 = (o5 >> 1) | (o6 << 2) | (o7 << 5);

            let dst_base = 1 + block * 3;
            dst[dst_base] = b0;
            dst[dst_base + 1] = b1;
            dst[dst_base + 2] = b2;
        }
    }
    Ok(out)
}

/// Exact inverse of [`pack_e8m0_rows`].
pub fn unpack_e8m0_rows(packed: &[u8], rows: usize, orig_cols: usize) -> Result<Vec<u8>> {
    let pcols = packed_cols(orig_cols)?;
    let expected = rows.checked_mul(pcols).ok_or_else(|| {
        WeightsError::ScaleBufferLength(format!(
            "rows * packed_cols overflow: {rows} * {pcols}"
        ))
    })?;
    if packed.len() != expected {
        return Err(WeightsError::ScaleBufferLength(format!(
            "expected {expected} packed bytes ({rows} rows x {pcols} cols), got {}",
            packed.len()
        )));
    }
    if rows == 0 {
        return Ok(Vec::new());
    }

    let out_len = rows.checked_mul(orig_cols).ok_or_else(|| {
        WeightsError::ScaleBufferLength(format!(
            "rows * orig_cols overflow: {rows} * {orig_cols}"
        ))
    })?;
    let mut out = vec![0u8; out_len];
    let blocks = orig_cols / 8;

    for row in 0..rows {
        let src = &packed[row * pcols..(row + 1) * pcols];
        let row_base = src[0];
        let dst = &mut out[row * orig_cols..(row + 1) * orig_cols];
        for block in 0..blocks {
            let src_base = 1 + block * 3;
            let bits = u32::from(src[src_base])
                | (u32::from(src[src_base + 1]) << 8)
                | (u32::from(src[src_base + 2]) << 16);
            let dst_base = block * 8;
            for k in 0..8 {
                let offset = ((bits >> (3 * k)) & 7) as u8;
                dst[dst_base + k] = row_base.wrapping_add(offset);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_rows(rows: usize, cols: usize, bases: &[u8], seed: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * cols);
        let mut state = seed;
        for row in 0..rows {
            let base = bases[row % bases.len()];
            for _ in 0..cols {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let delta = ((state >> 24) % 8) as u8;
                out.push(base.wrapping_add(delta));
            }
        }
        out
    }

    #[test]
    fn packed_cols_matches_reference() {
        assert_eq!(packed_cols(8).unwrap(), 4);
        assert_eq!(packed_cols(72).unwrap(), 28);
        assert_eq!(packed_cols(160).unwrap(), 61);
        assert!(packed_cols(0).is_err());
        assert!(packed_cols(12).is_err());
        assert!(packed_cols(7).is_err());
    }

    #[test]
    fn exact_bit_layout_matches_formula() {
        // One row of 8 values with offsets 0..=7.
        let scales = [100u8, 101, 102, 103, 104, 105, 106, 107];
        let packed = pack_e8m0_rows(&scales, 1, 8).unwrap();
        assert_eq!(packed.len(), 4);
        assert_eq!(packed[0], 100);
        // bits = 0 | 1<<3 | 2<<6 | 3<<9 | 4<<12 | 5<<15 | 6<<18 | 7<<21
        let bits: u32 = (0..8)
            .map(|k| (k as u32) << (3 * k))
            .fold(0u32, |acc, value| acc | value);
        assert_eq!(packed[1], (bits & 0xFF) as u8);
        assert_eq!(packed[2], ((bits >> 8) & 0xFF) as u8);
        assert_eq!(packed[3], ((bits >> 16) & 0xFF) as u8);
        assert_eq!(
            packed[1..],
            [
                (0u8) | (1 << 3) | ((2 & 3) << 6),
                (2 >> 2) | (3 << 1) | (4 << 4) | ((5 & 1) << 7),
                (5 >> 1) | (6 << 2) | (7 << 5),
            ]
        );
        let unpacked = unpack_e8m0_rows(&packed, 1, 8).unwrap();
        assert_eq!(unpacked, scales);
    }

    #[test]
    fn roundtrip_across_shapes() {
        let bases = [100u8, 110, 120, 130, 140, 150, 160, 200];
        for (rows, cols) in [(1usize, 8usize), (37, 72), (128, 160), (2, 512)] {
            let raw = make_rows(rows, cols, &bases, 42 + rows as u32 + cols as u32);
            let packed = pack_e8m0_rows(&raw, rows, cols).unwrap();
            let pcols = packed_cols(cols).unwrap();
            assert_eq!(packed.len(), rows * pcols);
            let unpacked = unpack_e8m0_rows(&packed, rows, cols).unwrap();
            assert_eq!(unpacked, raw);
        }
    }

    #[test]
    fn empty_rows_roundtrip() {
        let packed = pack_e8m0_rows(&[], 0, 72).unwrap();
        assert!(packed.is_empty());
        let unpacked = unpack_e8m0_rows(&[], 0, 72).unwrap();
        assert!(unpacked.is_empty());
    }

    #[test]
    fn span_eight_is_rejected_with_row_and_span() {
        let rows = 16usize;
        let cols = 72usize;
        let mut raw = vec![120u8; rows * cols];
        raw[7 * cols + 19] = 128; // span 8 in row 7
        let err = pack_e8m0_rows(&raw, rows, cols).unwrap_err();
        match err {
            WeightsError::ScaleSpanExceeded { row, span } => {
                assert_eq!(row, 7);
                assert_eq!(span, 8);
            }
            other => panic!("unexpected error: {other:?}"),
        }

        // Span exactly 7 is accepted.
        let mut ok = vec![120u8; rows * cols];
        ok[3 * cols] = 127;
        let packed = pack_e8m0_rows(&ok, rows, cols).unwrap();
        assert_eq!(unpack_e8m0_rows(&packed, rows, cols).unwrap(), ok);
    }

    #[test]
    fn buffer_length_mismatches_are_rejected() {
        assert!(matches!(
            pack_e8m0_rows(&[0u8; 15], 2, 8),
            Err(WeightsError::ScaleBufferLength(_))
        ));
        assert!(matches!(
            unpack_e8m0_rows(&[0u8; 7], 2, 8),
            Err(WeightsError::ScaleBufferLength(_))
        ));
        assert!(matches!(
            pack_e8m0_rows(&[0u8; 8], 1, 12),
            Err(WeightsError::InvalidScaleShape(_))
        ));
    }
}
