---
layout: page
permalink: /teaching/
title: teaching
description: Courses taught in the Data Science department of IUT Nice Côte d'Azur (2023-2026).
nav: true
nav_order: 6
---

<div class="row row-cols-1 row-cols-md-2">
{% assign courses = site.teachings | sort: "importance" %}
{% for course in courses %}
  <div class="col mb-4">
    <a href="{{ course.url | relative_url }}">
      <div class="card hoverable h-100">
        <div class="card-body">
          <h3 class="card-title">{{ course.title }}</h3>
          <p class="card-text">{{ course.description }}</p>
          <p class="card-text"><small>{{ course.semester }} {{ course.year }}</small></p>
        </div>
      </div>
    </a>
  </div>
{% endfor %}
</div>
