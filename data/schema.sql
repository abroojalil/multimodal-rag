-- Northwind Coffee store database
CREATE TABLE stores (id INT PRIMARY KEY, name TEXT, city TEXT, manager TEXT, opened DATE);
CREATE TABLE employees (id INT PRIMARY KEY, store_id INT REFERENCES stores(id), name TEXT, role TEXT);

INSERT INTO stores VALUES (1, 'Riverside', 'Springfield', 'Priya Haddad', '2021-03-15');
INSERT INTO stores VALUES (2, 'Harbor', 'Springfield', 'Tomas Reyes', '2023-06-01');
INSERT INTO stores VALUES (3, 'Old Town', 'Shelbyville', 'Mei Lin', '2026-11-20');

INSERT INTO employees VALUES (10, 1, 'Sam Okafor', 'Head barista');
INSERT INTO employees VALUES (11, 1, 'Lena Fischer', 'Barista');
INSERT INTO employees VALUES (12, 2, 'Omar Siddiqui', 'Head barista');
INSERT INTO employees VALUES (13, 2, 'Grace Kim', 'Shift lead');
