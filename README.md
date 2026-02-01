# CSIRO - Image2Biomass Prediction
This repository contains our solution to the [CSIRO - Image2Biomass Prediction](https://www.kaggle.com/competitions/csiro-biomass/overview) Kaggle competition. 
The goal of the competition is to predict pasture biomass components from images and auxiliary data, 
helping farmers and researchers make better grazing and land-management decisions.

## Problem Overview
Pasture biomass (the amount of available feed in a paddock) is a critical factor in sustainable livestock management. Traditional measurement methods are either:
- Accurate but slow (e.g., clip-and-weigh),
- Fast but unreliable (e.g., plate or capacitance meters), or
- Scalable but coarse (e.g., remote sensing without species separation).

This competition challenged participants to build machine learning models that estimate pasture biomass using:
- RGB pasture images
- Ground-truth biomass measurements
- Publicly available datasets (e.g., NDVI)
- Professionally annotated data from Australian pastures across seasons, regions, and species mixes

Accurate predictions enable better grazing decisions, improved animal welfare, and more sustainable agricultural systems.

## Solution diagram
![pipeline.png](assets/pipeline.png)