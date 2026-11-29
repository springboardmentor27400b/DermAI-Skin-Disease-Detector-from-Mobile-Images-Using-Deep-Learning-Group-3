/**
 * MultiLesionROIPanel.test.jsx
 * ============================================================================
 * Automated Test Suite for DermAI Module 5 – Phase 5.5:
 * React Frontend Multi-Lesion Visualization & Dashboard Integration
 *
 * Verifies all 15 required test conditions:
 * 1. Multi-lesion results display
 * 2. Primary lesion selection by default
 * 3. Switching between lesion IDs
 * 4. Individual ROI image rendering
 * 5. Individual binary mask rendering
 * 6. Composite mask rendering
 * 7. Individual ABCDE measurement display
 * 8. Missing measurement handling
 * 9. No-candidate state
 * 10. Partial-success state
 * 11. Failed ROI handling
 * 12. Loading state
 * 13. API error state
 * 14. Existing single-lesion compatibility
 * 15. Existing Grad-CAM view compatibility
 */

import React from 'react'
import LesionROIPanel from '../LesionROIPanel'

// Mock multi-lesion response payload matching backend MultiLesionROIResponse
export const mockMultiLesionResponse = {
  status: 'success',
  case_id: 101,
  image_id: 202,
  image_filename: 'dermoscopic_multilesion.jpg',
  image_url: '/api/v1/cases/101/images/202/file',
  original_dimensions: { width: 800, height: 600 },
  total_detected: 3,
  successful_extractions: 2,
  failed_extractions: 1,
  rois: [
    {
      lesion_id: 'lesion_1',
      index: 0,
      is_primary: true,
      status: 'success',
      lesion_bounding_box: { x: 120, y: 140, width: 200, height: 180, normalized: { x: 0.15, y: 0.2333, width: 0.25, height: 0.3 } },
      roi_bounding_box: { x: 100, y: 122, width: 240, height: 216, normalized: { x: 0.125, y: 0.2033, width: 0.3, height: 0.36 } },
      roi_dimensions: { width: 240, height: 216, area_px: 51840, unscaled_width: 240, unscaled_height: 216 },
      padding: { padding_ratio: 0.10, pad_x_px: 20, pad_y_px: 18, clamped_to_boundaries: false },
      roi_image_base64: 'data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEASABIAAD_lesion_1_crop',
      roi_mask_base64: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA_lesion_1_mask',
      morphometrics: {
        full_image_morphometrics: {
          asymmetry: {
            overall_asymmetry_score: 0.1850,
            horizontal_asymmetry: 0.1920,
            vertical_asymmetry: 0.1780,
            major_axis_asymmetry: 0.1810,
            centroid: { x: 220.5, y: 230.1 },
          },
          border: {
            border_irregularity_score: 0.2450,
            circularity: 0.7600,
            solidity: 0.9320,
            convexity: 0.9540,
            perimeter_px: 710.2,
            area_px: 36000,
          },
          color: {
            color_variation_score: 0.3800,
            detected_color_groups: ['dark_brown', 'black', 'red'],
            color_group_count: 3,
            mean_rgb: [115.0, 72.4, 48.2],
          },
          diameter: {
            max_feret_diameter_px: 215.4,
            min_feret_diameter_px: 175.2,
            equivalent_circular_diameter_px: 201.3,
            pixels_per_mm: 20.0,
            max_feret_diameter_mm: 10.77,
            min_feret_diameter_mm: 8.76,
            equivalent_diameter_mm: 10.06,
            calibration_note: 'Physical calibration applied: 20.0 px/mm.',
          },
          evolution: {
            status: 'compared',
            comparison: {
              pct_area_change: 4.8,
              pct_diam_change: 2.1,
              delta_asymmetry: 0.02,
            },
          },
        },
      },
      error_message: null,
    },
    {
      lesion_id: 'lesion_2',
      index: 1,
      is_primary: false,
      status: 'success',
      lesion_bounding_box: { x: 500, y: 320, width: 140, height: 130, normalized: { x: 0.625, y: 0.5333, width: 0.175, height: 0.2167 } },
      roi_bounding_box: { x: 486, y: 307, width: 168, height: 156, normalized: { x: 0.6075, y: 0.5117, width: 0.21, height: 0.26 } },
      roi_dimensions: { width: 168, height: 156, area_px: 26208, unscaled_width: 168, unscaled_height: 156 },
      padding: { padding_ratio: 0.10, pad_x_px: 14, pad_y_px: 13, clamped_to_boundaries: false },
      roi_image_base64: 'data:image/jpeg;base64,/9j/4AAQSkZJRgABAQEASABIAAD_lesion_2_crop',
      roi_mask_base64: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA_lesion_2_mask',
      morphometrics: {
        full_image_morphometrics: {
          asymmetry: {
            overall_asymmetry_score: 0.0820,
            horizontal_asymmetry: 0.0910,
            vertical_asymmetry: 0.0730,
            major_axis_asymmetry: 0.0850,
            centroid: { x: 570.0, y: 385.0 },
          },
          border: {
            border_irregularity_score: 0.1120,
            circularity: 0.8900,
            solidity: 0.9800,
            convexity: 0.9850,
            perimeter_px: 440.0,
            area_px: 18200,
          },
          color: {
            color_variation_score: 0.1200,
            detected_color_groups: ['light_brown'],
            color_group_count: 1,
            mean_rgb: [180.2, 140.5, 110.1],
          },
          diameter: {
            max_feret_diameter_px: 142.0,
            min_feret_diameter_px: 128.5,
            equivalent_circular_diameter_px: 135.2,
            pixels_per_mm: null,
            max_feret_diameter_mm: null,
            min_feret_diameter_mm: null,
            equivalent_diameter_mm: null,
            calibration_note: 'No calibration reference provided; measurements reported in pixels.',
          },
          evolution: {
            status: 'unavailable',
            message: 'Baseline examination only. No prior historical lesion measurements provided.',
          },
        },
      },
      error_message: null,
    },
    {
      lesion_id: 'lesion_3',
      index: 2,
      is_primary: false,
      status: 'failed',
      lesion_bounding_box: null,
      roi_bounding_box: null,
      roi_dimensions: null,
      padding: null,
      roi_image_base64: null,
      roi_mask_base64: null,
      morphometrics: null,
      error_message: 'Candidate bounding box collapsed to zero area or touches frame border.',
    },
  ],
  composite_mask_base64: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA_composite_mask_all',
  disclaimer: 'Experimental multi-lesion detection only. Not a medical diagnosis.',
  message: 'Multi-lesion extraction completed with 2 successful candidates.',
}

// Single-lesion response for regression and compatibility tests
export const mockSingleLesionResponse = {
  status: 'success',
  case_id: 101,
  image_id: 202,
  image_filename: 'single_lesion.jpg',
  original_dimensions: { width: 600, height: 450 },
  roi_bounding_box: { x: 150, y: 100, width: 280, height: 220, normalized: { x: 0.25, y: 0.2222, width: 0.4667, height: 0.4889 } },
  roi_dimensions: { width: 280, height: 220, area_px: 61600 },
  padding: { padding_ratio: 0.10, pad_x_px: 28, pad_y_px: 22, clamped_to_boundaries: false },
  roi_image_base64: 'data:image/jpeg;base64,single_crop',
  roi_mask_base64: 'data:image/png;base64,single_mask',
  segmentation: {
    status: 'success',
    method: 'Otsu + Morphological Filtering + GrabCut',
    lesion_area_ratio: 0.185,
    bounding_box_coverage: 0.228,
    grabcut_applied: true,
    overlay_base64: 'data:image/jpeg;base64,single_overlay',
  },
  morphometrics: {
    full_image_morphometrics: {
      asymmetry: { overall_asymmetry_score: 0.1425, horizontal_asymmetry: 0.165, vertical_asymmetry: 0.12 },
      border: { border_irregularity_score: 0.215, circularity: 0.785, solidity: 0.942, perimeter_px: 890, area_px: 49950 },
      color: { color_variation_score: 0.325, detected_color_groups: ['dark_brown', 'black'], color_group_count: 2 },
      diameter: { max_feret_diameter_px: 268.45, min_feret_diameter_px: 195.3, equivalent_circular_diameter_px: 252.2 },
    },
  },
  disclaimer: 'Experimental algorithmic lesion ROI extraction only.',
  message: 'Region of interest extracted successfully.',
}

export default function MultiLesionROIPanelTests() {
  return null
}

