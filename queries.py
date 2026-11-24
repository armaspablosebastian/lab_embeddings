
template_person_data = """
WITH sample AS (
                    SELECT person_id, full_name, followers, connections, is_top_voice, work_experiences, education,
                           identifiers.linkedin_url AS linkedin_url
                    FROM dolphcloud_prod_catalog.gold.li_full_person
                    WHERE person_id BETWEEN {start_person_id} AND {end_person_id}
                ),
                work_exp_flat AS (
                    SELECT
                        p.person_id,
                        we.company_id,
                        pos.job_title_id,
                        pos.job_title_name,
                        pos.start_date,
                        pos.end_date
                    FROM sample p
                    LATERAL VIEW EXPLODE(p.work_experiences) AS we
                    LATERAL VIEW EXPLODE(we.positions) AS pos
                ),
                work_exp AS (
                    SELECT
                        f.person_id,
                        COLLECT_LIST(STRUCT(
                            f.job_title_id,
                            f.job_title_name,
                            f.start_date,
                            f.end_date,
                            f.company_id,
                            c.normalized_company_name  AS company_name,
                            c.followers                AS company_followers,
                            c.employees                AS company_employees,
                            c.founded                  AS company_founded,
                            c.specialties              AS company_specialties,
                            c.summary                  AS company_summary,
                            i.description              AS industry,
                            cs.description             AS company_size,
                            cs.head_count_min,
                            cs.head_count_max,
                            l.country_name,
                            l.continent_name,
                            l.admin_area_1_name,
                            l.normalized_description   AS hq_location
                        )) AS work_experiences
                    FROM work_exp_flat f
                    LEFT JOIN dolphcloud_prod_catalog.gold.li_companies c
                        ON f.company_id = c.company_id
                    LEFT JOIN dolphcloud_prod_catalog.gold.industries i
                        ON c.industry_id = i.id
                    LEFT JOIN dolphcloud_prod_catalog.gold.company_sizes cs
                        ON c.company_size_id = cs.id
                    LEFT JOIN dolphcloud_prod_catalog.gold.location l
                        ON c.headquarter_location_id = l.location_id
                    GROUP BY f.person_id
                ),
                edu_flat AS (
                    SELECT
                        p.person_id,
                        ed.company_id,
                        ed.degree,
                        ed.grade,
                        ed.field_of_study,
                        ed.start_date,
                        ed.end_date
                    FROM sample p
                    LATERAL VIEW EXPLODE(p.education) AS ed
                ),
                edu AS (
                    SELECT
                        f.person_id,
                        COLLECT_LIST(STRUCT(
                            f.company_id,
                            f.degree,
                            f.grade,
                            f.field_of_study,
                            f.start_date,
                            f.end_date,
                            c.normalized_company_name  AS company_name,
                            c.followers                AS company_followers,
                            c.employees                AS company_employees,
                            c.founded                  AS company_founded,
                            c.specialties              AS company_specialties,
                            c.summary                  AS company_summary,
                            i.description              AS industry,
                            cs.description             AS company_size,
                            cs.head_count_min,
                            cs.head_count_max,
                            l.country_name,
                            l.continent_name,
                            l.admin_area_1_name,
                            l.normalized_description   AS hq_location
                        )) AS education
                    FROM edu_flat f
                    LEFT JOIN dolphcloud_prod_catalog.gold.li_companies c
                        ON f.company_id = c.company_id
                    LEFT JOIN dolphcloud_prod_catalog.gold.industries i
                        ON c.industry_id = i.id
                    LEFT JOIN dolphcloud_prod_catalog.gold.company_sizes cs
                        ON c.company_size_id = cs.id
                    LEFT JOIN dolphcloud_prod_catalog.gold.location l
                        ON c.headquarter_location_id = l.location_id
                    GROUP BY f.person_id
                )
                SELECT
                    s.person_id,
                    s.full_name,
                    s.followers,
                    s.connections,
                    s.is_top_voice,
                    s.linkedin_url,
                    w.work_experiences,
                    e.education
                FROM sample s
                LEFT JOIN work_exp w ON s.person_id = w.person_id
                LEFT JOIN edu e ON s.person_id = e.person_id
"""

get_max_id_query = """
select max(person_id) as max_person_id from dolphcloud_prod_catalog.gold.li_full_person;
"""

