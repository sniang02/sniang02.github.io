---
layout: page
title: teaching
permalink: /teaching/
description: Courses taught in the Data Science department of IUT Nice Côte d'Azur (2023-2026).
nav: true
nav_order: 5
---

<div class="teaching">
  <div class="row row-cols-1 row-cols-md-2">
  {% assign courses = site.teachings | sort: "year" | reverse %}
  {% for course in courses %}
    <div class="col mb-4">
      <a href="{{ course.url | relative_url }}">
        <div class="card hoverable">
          <div class="card-body">
            <h3 class="card-title">{{ course.title }}</h3>
            <p class="card-text">{{ course.description }}</p>
            <p class="card-text"><small>{{ course.year }}</small></p>
          </div>
        </div>
      </a>
    </div>
  {% endfor %}
  </div>
</div>
