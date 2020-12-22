# Changelog

## [Unreleased]

## [1.0.2] - [2020-12-23]

### Changed
- Landsat and Sentinel2 fractional cover images now scaled the same way. Output values are between 0 and 100
  with null values set to 255.

### Added
- Basic version of fractionalcover3 using tensorflow lite.

### Fixed
 - Bug in input null values fixed (#9, !10) and output null values fixed (#2, !7)
